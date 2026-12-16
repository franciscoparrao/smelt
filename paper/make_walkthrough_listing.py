"""Write the case-study listing of the manuscript from the example itself.

Reads examples/case_study_walkthrough.rs and its output
(replication/case_study_walkthrough_output.txt, replication step D1) and writes
listings/walk_step<N>.tex, one CodeChunk per numbered step of the example, so
the code printed in the paper is the code that runs.

Run from paper/:  python3 make_walkthrough_listing.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "examples", "case_study_walkthrough.rs")
OUT = os.path.join(HERE, "replication", "case_study_walkthrough_output.txt")
DST = os.path.join(HERE, "listings")
WIDTH = 76

src = open(SRC).read()
uses = [l for l in src.split("\n") if l.startswith("use ")]
body = src[src.index("fn main() -> Result<()> {\n") + len("fn main() -> Result<()> {\n"):]
body = body[:body.rindex("    Ok(())")]
lines = [l[4:] if l.startswith("    ") else l for l in body.rstrip("\n").split("\n")]
starts = [i for i, l in enumerate(lines) if re.match(r"// \d\. ", l)]
steps = [lines[a:b] for a, b in zip(starts, starts[1:] + [len(lines)])]
assert len(steps) == 5, len(steps)
steps[0] = uses + [""] + steps[0]

blocks = [b.strip("\n") for b in open(OUT).read().split("\n\n")]
assert len(blocks) == 4, len(blocks)
output = {1: blocks[0], 3: blocks[1], 4: blocks[2], 5: blocks[3]}

os.makedirs(DST, exist_ok=True)
for n, code in enumerate(steps, 1):
    while code and not code[-1].strip():
        code.pop()
    for l in code:
        assert len(l) <= WIDTH, (n, len(l), l)
    tex = ["\\begin{CodeChunk}", "\\begin{CodeInput}"] + code + ["\\end{CodeInput}"]
    if n in output:
        for l in output[n].split("\n"):
            assert len(l) <= WIDTH, (n, len(l), l)
        tex += ["\\begin{CodeOutput}", output[n], "\\end{CodeOutput}"]
    tex += ["\\end{CodeChunk}", ""]
    open(os.path.join(DST, f"walk_step{n}.tex"), "w").write("\n".join(tex))
    print(f"step {n}: {len(code)} lines of code" + (", with output" if n in output else ""))
