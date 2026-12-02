"""LLM prior of KAFS: prompt templates, elicitation, the averaging rule and prior files.

The prior is a score in [0, 100] per feature name, elicited once per task from the feature names and a one-sentence
task description only (no data values). The query is repeated (default 3 times) with the names in a different random
order; the prior is the mean over the replies that scored a name, else the median of all scores of the replies
(mean_rule). A reply missing more than 2% of the names is re-queried (up to 3 total attempts); a task needs >= 2 valid replies and
>= 5 distinct mean scores.

The default backend calls the Claude Code CLI as in the study (claude -p --model opus, no tools, no MCP servers,
no session persistence, JSON output, run from an empty directory). Any other LLM can be used by passing `ask`:
`openai_api(model, ...)` gives one for every service with the OpenAI chat-completions format, and any function
ask(system, prompt) that returns the text of the reply works as well (see `elicit`).
"""
import json
import os
import random
import re
import statistics
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

SYSTEM_BREAST = ("You are an expert in cancer biology, tumour genomics and gene-expression biomarkers. You score candidate "
          "features using only your own knowledge. Reply with the requested JSON object only: no prose, no code "
          "fences.")

PROMPT_BREAST = ("Prediction task: from bulk tumour mRNA expression (microarray) of primary breast cancers, distinguish "
          "{g1} from {g0}.\n\n"
          "Below are the {d} genes that were measured. For EVERY gene give an integer score from 0 to 100: your "
          "belief that this gene's expression level is among the most informative single features for this "
          "particular prediction (100 = certainly among the most informative, 0 = no relation). Use the whole range; "
          "most genes should get low scores. Judge each gene for this task specifically, not for breast cancer in "
          "general.\n\n"
          "Return one JSON object that maps each gene symbol, written exactly as below, to its integer score, "
          "covering all {d} genes.\n\nGenes: {genes}")


SYSTEM_TABULAR = ("You are an expert data scientist with broad domain knowledge. You score candidate features using only "
            "your own knowledge. Reply with the requested JSON object only: no prose, no code fences.")

PROMPT_TABULAR = ("Prediction task: from data on {domain}, distinguish {g1} from {g0}.\n\n"
            "Below are the {d} features that were measured. For EVERY feature give an integer score from 0 to 100: "
            "your belief that this feature is among the most informative single features for this particular "
            "prediction (100 = certainly among the most informative, 0 = no relation). Use the whole range; most "
            "features should get low scores. Judge each feature for this task specifically.\n\n"
            "Return one JSON object that maps each feature name, written exactly as below, to its integer score, "
            "covering all {d} features.\n\nFeatures: {names}")


def parse_cli(stdout, names):
    ev = json.loads(stdout)
    res = ev[-1] if isinstance(ev, list) else ev
    if res.get("is_error") or res.get("subtype") != "success":
        raise ValueError(f"cli error: {str(res)[:300]}")
    txt = res["result"].strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    obj = json.loads(m.group(0))
    up = {str(k).strip().upper(): v for k, v in obj.items()}
    scores = {}
    for n in names:
        v = up.get(n.upper())
        if isinstance(v, (int, float)) and 0 <= v <= 100:
            scores[n] = float(v)
    models = sorted((res.get("modelUsage") or {}).keys())
    return scores, models


def parse_reply(text, names):
    """Scores {name: score} from the plain text of a reply, by the rule of parse_cli: the text from its first "{" to
    its last "}" must be one JSON object (prose or code fences around it are ignored); names are matched without
    regard to case and only numbers in [0, 100] are kept. A reasoning block that ends with "</think>" (some local
    models put it in front of the answer) is skipped."""
    text = text.rsplit("</think>", 1)[-1]
    return parse_cli(json.dumps({"subtype": "success", "result": text}), names)[0]


def _is_cli_output(text):
    """True for the JSON stdout of the Claude Code CLI: one result object, or a list of events that ends with it.
    The object is known by "type": "result", or by a text "subtype" together with a text "result"; a plain reply
    that scores features of these names has numbers there."""
    try:
        ev = json.loads(text)
    except ValueError:
        return False
    res = ev[-1] if isinstance(ev, list) and ev else ev
    return isinstance(res, dict) and (res.get("type") == "result" or (isinstance(res.get("subtype"), str)
                                                                      and isinstance(res.get("result"), str)))


def parse_answer(ans, names):
    """(scores, model names) from what an `ask` function returned: the text of the reply, a pair (text of the reply,
    model name), or the JSON stdout of the Claude Code CLI."""
    model = None
    if isinstance(ans, (tuple, list)):
        if len(ans) != 2:
            raise TypeError("ask must return the reply text or the pair (reply text, model name)")
        ans, model = ans
    if not isinstance(ans, str):
        raise TypeError("ask must return the reply text or the pair (reply text, model name)")
    if model is None and _is_cli_output(ans):
        return parse_cli(ans, names)
    return parse_reply(ans, names), ([str(model)] if model else [])


_SUB, _NEW = "distinguish {g1} from {g0}", "predict {target}"
PROMPT_BREAST_REG = PROMPT_BREAST.replace(_SUB, _NEW)
PROMPT_TABULAR_REG = PROMPT_TABULAR.replace(_SUB, _NEW)
MAX_MISSING, TRIES, MIN_GOOD, MIN_DISTINCT = 0.02, 3, 2, 5


def build_prompt(order, kind="tabular", task="classification", domain=None, group1=None, group0=None, target=None):
    """(system, prompt) for the names in `order`. kind "breast" = the METABRIC expression template (symbols
    upper-cased), else the tabular template with a data-domain sentence. task "classification" needs group1 / group0
    (group1 = the positive class), "regression" needs target."""
    if kind == "breast":
        names = ", ".join(n.upper() for n in order)
        if task == "classification":
            return SYSTEM_BREAST, PROMPT_BREAST.format(g1=group1, g0=group0, d=len(order), genes=names)
        return SYSTEM_BREAST, PROMPT_BREAST_REG.format(target=target, d=len(order), genes=names)
    names = ", ".join(order)
    if task == "classification":
        return SYSTEM_TABULAR, PROMPT_TABULAR.format(domain=domain, g1=group1, g0=group0, d=len(order), names=names)
    return SYSTEM_TABULAR, PROMPT_TABULAR_REG.format(domain=domain, target=target, d=len(order), names=names)


def claude_cli(system, prompt, model="opus", timeout=900, workdir=None):
    """Ask the Claude Code CLI as in the study; returns its JSON stdout. Runs in `workdir` (default: a fresh empty
    temporary directory, so no project instructions are loaded)."""
    argv = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--no-session-persistence",
            "--output-format", "json", "--system-prompt", system, prompt]
    if workdir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return subprocess.run(argv, cwd=tmp, capture_output=True, text=True, timeout=timeout).stdout
    return subprocess.run(argv, cwd=workdir, capture_output=True, text=True, timeout=timeout).stdout


def openai_api(model, base_url=None, api_key=None, timeout=900, **body):
    """An `ask` function for a service with the OpenAI chat-completions format (OpenAI itself, the many providers
    and local servers that offer the same format): elicit(names, key, ask=openai_api("MODEL", base_url=...), ...).

    Every call POSTs the system and the user message to {base_url}/chat/completions and returns the pair (text of
    the reply, model name reported by the service). base_url is the root of the API (it usually ends with /v1); it
    defaults to $OPENAI_BASE_URL, else https://api.openai.com/v1. api_key defaults to $OPENAI_API_KEY; without a key
    no Authorization header is sent, which local servers accept. `body` adds fields to the request, e.g.
    temperature=0 or max_tokens=...; none is set by default. Only the standard library is used.

    The key goes into the Authorization header of the request to base_url and nowhere else: redirects are not
    followed, and the key (also in its JSON-escaped and URL-quoted forms) is replaced by *** in the error messages
    and in the model name that `ask` returns. Over plain http:// the key travels unencrypted and a configured proxy
    sees it too, so use that for local servers only."""
    root = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    if root.endswith("/chat/completions"):
        root = root[:-len("/chat/completions")].rstrip("/")
    if not root.lower().startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    url = root + "/chat/completions"
    if api_key is not None and not isinstance(api_key, str):
        raise TypeError("api_key must be a text (str)")
    key = _Secret((api_key if api_key is not None else os.environ.get("OPENAI_API_KEY") or "").strip())
    if key and not (key.isascii() and key.isprintable()):
        raise ValueError("the API key holds characters that cannot be sent in a header")
    forms = (key, key.replace("/", "\\/"), urllib.parse.quote(key, safe=""))    # as sent, JSON-escaped, URL-quoted
    forms = [_Secret(f) for f in dict.fromkeys(forms) if f]

    def hide(msg):
        for f in forms:
            msg = msg.replace(f, "***")
        return msg

    def ask(system, prompt):
        payload = dict(body, model=model, messages=[{"role": "system", "content": system},
                                                    {"role": "user", "content": prompt}])
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                     headers=dict({"Content-Type": "application/json"},
                                                  **({"Authorization": f"Bearer {key}"} if key else {})))
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:                          # the key is hidden before the text is cut
            detail = hide(e.read().decode("utf-8", "replace"))[:300]
            raise RuntimeError(hide(f"HTTP {e.code} from {url}: ") + detail) from None
        except Exception as e:  # noqa: BLE001  re-raised as it is unless its text holds the key
            shown = f"{type(e).__name__}: {e}"
            if hide(shown) != shown:
                raise RuntimeError(hide(shown)) from None
            raise
        try:
            out = json.loads(raw)
            choice = out["choices"][0]
            text = choice["message"].get("content")
        except (ValueError, LookupError, TypeError, AttributeError):
            raise RuntimeError(hide(f"unexpected answer from {url}: ") + hide(raw)[:300]) from None
        if isinstance(text, list):                                   # the content given in parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict) and p.get("type") == "text")
        if choice.get("finish_reason") == "length":
            raise RuntimeError("the reply was cut off at the output limit of the service (finish_reason: length); "
                               "allow a longer reply, e.g. openai_api(..., max_tokens=...)")
        if not isinstance(text, str) or not text.strip():
            why = hide(str(choice.get("finish_reason")))[:40]
            raise RuntimeError(f"the reply of the service has no text (finish_reason: {why})")
        return text, hide(str(out.get("model") or model))

    return ask


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is reported as an HTTP error: following it would send the Authorization header to another address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _Secret(str):
    """The API key: used as the text it is, but shown as *** wherever a value is printed for inspection."""

    def __repr__(self):
        return "'***'"


def mean_rule(per_rep, names):
    """Mean over the replies that scored a name, else the median of all scores of the replies."""
    reps = list(per_rep.values())
    allv = [float(v) for s in reps for v in s.values()]
    med = statistics.median(allv)
    out = {}
    for n in names:
        vs = [float(s[n]) for s in reps if n in s]
        out[n] = statistics.fmean(vs) if vs else med
    return out


def elicit(names, key, reps=3, ask=None, **prompt_kw):
    """Prior record {"key", "model_ids", "missing_per_rep", "mean", "per_rep", "filled_with_median"} for one task.
    prompt_kw go to build_prompt.

    ask(system, prompt) queries the LLM once (default claude_cli, the study's backend). It returns the text of the
    reply (the JSON object {name: score} that the prompt requests), or the pair (text, model name) to have the model
    recorded in "model_ids", or the JSON stdout of the Claude Code CLI. openai_api(...) builds such a function for
    services with the OpenAI chat-completions format. A call that raises, or whose reply cannot be read, is retried."""
    ask = ask or claude_cli
    parse = parse_cli if ask is claude_cli else parse_answer       # the default backend is read exactly as in the study
    if len({n.upper() for n in names}) != len(names):
        raise ValueError("names collide after upper-casing")
    good, last = [], None
    for k in range(reps):
        order = list(names)
        random.Random(f"g15|{key}|{k}").shuffle(order)              # the study's shuffle seed
        system, prompt = build_prompt(order, **prompt_kw)
        scores, models = {}, []
        for _ in range(TRIES):
            try:
                sc, md = parse(ask(system, prompt), names)
            except Exception as e:  # noqa: BLE001  a failed or unparseable reply is retried
                last = f"{type(e).__name__}: {e}"
                continue
            if len(sc) > len(scores):
                scores, models = sc, md
            if len(names) - len(scores) <= MAX_MISSING * len(names):
                break
            last = f"a reply scored {len(sc)} of the {len(names)} names"
        if len(names) - len(scores) <= MAX_MISSING * len(names):
            good.append((k, scores, models))
    if len(good) < MIN_GOOD:
        why = f" (last problem: {last[:300]})" if last else ""
        raise RuntimeError(f"{key}: fewer than {MIN_GOOD} valid replies{why}")
    per_rep = {str(k): s for k, s, _ in good}
    mean = mean_rule(per_rep, names)
    if len(set(mean.values())) < MIN_DISTINCT:
        raise RuntimeError(f"{key}: fewer than {MIN_DISTINCT} distinct prior scores")
    return {"key": key, "model_ids": sorted({x for _, _, m in good for x in m}),
            "missing_per_rep": [len(names) - len(s) for _, s, _ in good], "mean": mean, "per_rep": per_rep,
            "filled_with_median": statistics.median([float(v) for s in per_rep.values() for v in s.values()])}


def load_prior(path):
    with open(path) as fh:
        rec = json.load(fh)
    if mean_rule(rec["per_rep"], list(rec["mean"])) != {n: float(v) for n, v in rec["mean"].items()}:
        raise ValueError(f"{path}: the stored mean is not mean_rule over per_rep")
    return rec


def prior_vector(rec_or_mean, names):
    """float64 [len(names)] of the prior's mean scores in the order of `names` (every name must be scored)."""
    mean = rec_or_mean["mean"] if "mean" in rec_or_mean else rec_or_mean
    v = np.array([float(mean[n]) for n in names], dtype=np.float64)
    if not np.isfinite(v).all() or v.min() < 0 or v.max() > 100:
        raise ValueError("prior scores must be finite and in [0, 100]")
    return v
