"""Name guard of KAFS: decide from the feature names alone whether an LLM prior can carry information.

route(names) -> (route, counts, shares): "no_llm" (fall back to KAFS-data) when >= 90% of the names are generic codes
(f1, V3, x12, 123, ...) or when the names reduce to few stems (d >= 20 and at most max(3, 0.05 d) distinct names
after lower-casing and deleting digits); "probe" when >= 50% are microarray probe or database accession identifiers
(map them to gene symbols first, else fall back to KAFS-data); "fusion" (KAFS with the LLM prior) otherwise.
"""
import re

PROBE_RE = re.compile(r"(?:\d+(?:_[a-z]{1,2})?_at"                          # Affymetrix numeric: 1007_s_at
                      r"|[A-Z]{1,2}\d{5,6}(?:_[A-Za-z0-9]{1,3})*_at"          # accession style: M12345_at, M97935_5_at
                      r"|HG\d+-HT\d+(?:_[A-Za-z0-9]{1,3})*_at"                 # HuGeneFL HG..-HT.._at
                      r"|hum_alu_at|AFFX-[A-Za-z0-9_./\-]+"                    # Affymetrix controls
                      r"|ILMN_\d+|A_\d+_P\d+"                                  # Illumina, Agilent
                      r"|(?:NM|NR|XM|XR|NP|XP)_\d+(?:\.\d+)?"                    # RefSeq accessions
                      r"|ENS[A-Z]*[GTP]\d{6,}(?:\.\d+)?"                        # Ensembl ids
                      r"|[A-Z]{1,2}\d{5,6}(?:\.\d+)?)")

CODE_RE = re.compile(r"(?:f|v|x|d|var|feat|feature|col|column|attr|att|attribute|a|c|p|otu|asv)[_\-.]?\d+|\d+"
                     r"|MZ[\-+]?[0-9.]+(?:E[\-+]?\d+)?", re.I)

ROUTE_CODE, ROUTE_PROBE = 0.9, 0.5

STEM_MIN_D, STEM_MAX_ABS, STEM_MAX_FRAC = 20, 3, 0.05

def kind(name):
    s = str(name).strip()
    if PROBE_RE.fullmatch(s):
        return "probe"
    if CODE_RE.fullmatch(s):
        return "code"
    return "semantic"

def route(names):
    n = len(names)
    if n == 0:
        raise ValueError("no names")
    c = {"semantic": 0, "probe": 0, "code": 0}
    for x in names:
        c[kind(x)] += 1
    share = {k: v / n for k, v in c.items()}
    if share["code"] >= ROUTE_CODE:
        r = "no_llm"
    elif share["probe"] >= ROUTE_PROBE:
        r = "probe"
    else:
        r = "fusion"
        stems = {re.sub(r"\d+", "", str(x)).lower() for x in names}
        if n >= STEM_MIN_D and len(stems) <= max(STEM_MAX_ABS, STEM_MAX_FRAC * n):
            r = "no_llm"                              # stem rule: "input1, input2, ..." style numbered names
    return r, c, share

