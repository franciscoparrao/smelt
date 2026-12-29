#!/usr/bin/env python3
"""Readable Word version of the JSS manuscript, for co-author review.

The JSS class is not understood by pandoc, so the LaTeX source is first
rewritten into plain article LaTeX: inputs are inlined, the front matter
(title, authors, abstract, keywords) is moved into the body, the JSS macros
and code environments are mapped to standard ones, and every \\ref, table
number and equation number is taken from the .aux file of the last LaTeX
run, so that the numbering in Word matches the PDF. Citations are resolved
by pandoc from refs.bib.

Usage (after compiling the PDF, from paper/):
    python3 make_word.py article.tex out.docx
    python3 make_word.py supplement.tex out_supplement.docx
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def braces(s, i):
    """Return (content, end) of the brace group that opens at s[i] == '{'."""
    assert s[i] == "{", s[i:i + 20]
    depth, j = 0, i
    while True:
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def take(s, macro):
    """Remove \\macro{...} from s; return (argument or None, s without it)."""
    m = re.search(r"\\" + macro + r"\s*\{", s)
    if not m:
        return None, s
    arg, end = braces(s, m.end() - 1)
    return arg, s[:m.start()] + s[end:]


def inline_inputs(s):
    def repl(m):
        name = m.group(1)
        path = os.path.join(HERE, name if name.endswith(".tex") else name + ".tex")
        return inline_inputs(open(path, encoding="utf8").read())
    return re.sub(r"\\input\{([^}]+)\}", repl, s)


def labels(aux_path):
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", open(aux_path, encoding="utf8").read()):
        out[m.group(1)] = m.group(2)
    return out


def main(src, out):
    base = os.path.splitext(os.path.basename(src))[0]
    s = inline_inputs(open(os.path.join(HERE, src), encoding="utf8").read())
    # comments, but not inside code listings (where % is text)
    parts = re.split(r"(\\begin\{(?:CodeInput|CodeOutput|Code|verbatim)\}.*?\\end\{(?:CodeInput|CodeOutput|Code|verbatim)\})", s, flags=re.S)
    s = "".join(x if k % 2 else re.sub(r"(?m)(?<!\\)%.*$", "", x) for k, x in enumerate(parts))
    num = labels(os.path.join(HERE, base + ".aux"))

    # user macros with a fixed expansion (\newcommand{\name}{text})
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}", s):
        s = re.sub(r"\\" + m.group(1) + r"(\{\})?(?![A-Za-z])", lambda _m, v=m.group(2): v, s)

    title, s = take(s, "title")
    author, s = take(s, "author")
    abstract, s = take(s, "Abstract")
    keywords, s = take(s, "Keywords")
    for junk in ("Plainauthor", "Plaintitle", "Shorttitle", "Plainkeywords", "Address"):
        _, s = take(s, junk)
    body = s[s.index("\\begin{document}") + len("\\begin{document}"):s.index("\\end{document}")]

    authors = re.sub(r"\\\\[^\\]*?(?=\\And|\\AND|$)", "", author or "", flags=re.S)
    authors = re.sub(r"\s*\\(And|AND)\s*", ", ", authors).strip()

    # numbering from the .aux file
    def ref(m):
        return num.get(m.group(1), "??")
    body = re.sub(r"\\ref\{([^}]+)\}", ref, body)

    def caption(m):
        kind = "Table" if m.group(1).startswith("tab:") else "Figure"
        return "\\caption{%s %s. " % (kind, num.get(m.group(1), "?"))
    body = re.sub(r"\\caption\{\s*\\label\{([^}]+)\}\s*", caption, body)

    def equation(m):
        inner = m.group(1)
        lab = re.search(r"\\label\{([^}]+)\}", inner)
        inner = re.sub(r"\\label\{[^}]+\}", "", inner)
        tag = "\\qquad\\text{(%s)}" % num.get(lab.group(1), "?") if lab else ""
        return "\\begin{equation*}%s%s\\end{equation*}" % (inner.rstrip(), tag)
    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", equation, body, flags=re.S)
    body = re.sub(r"\\label\{[^}]+\}", "", body)

    # JSS code environments and layout commands
    body = re.sub(r"\\begin\{(CodeChunk)\}|\\end\{(CodeChunk)\}", "", body)
    body = re.sub(r"\\begin\{(CodeInput|CodeOutput|Code)\}", r"\\begin{verbatim}", body)
    body = re.sub(r"\\end\{(CodeInput|CodeOutput|Code)\}", r"\\end{verbatim}", body)
    body = body.replace("{\\sloppy", "{").replace("\\par}", "}")
    body = re.sub(r"\\begin\{(table|figure)\}\[[^\]]*\]", r"\\begin{\1}", body)
    body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", body)
    body = re.sub(r">\{\\raggedright\\arraybackslash\}", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"(?m)^(\\begin\{tabular\}.*)$", lambda m: re.sub(r"@\{[^{}]*\}", "", m.group(1)), body)
    body = re.sub(r"\$(\d+)\\pm(\d+)\$", "\\1 ± \\2", body)  # table cells as text, not math
    body = body.replace("$^\\dagger$", "\\textsuperscript{†}")
    body = body.replace("scaling.pdf", "scaling.png")
    body = body.replace("\\bibliography{refs}", "\\section*{References}")

    tex = r"""\documentclass{article}
\usepackage{amsmath,amssymb,booktabs,array,graphicx}
\usepackage[round]{natbib}
\newcommand{\pkg}[1]{\textbf{#1}}
\newcommand{\proglang}[1]{\textsf{#1}}
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\fct}[1]{\texttt{#1()}}
\newcommand{\class}[1]{`\texttt{#1}'}
\newcommand{\email}[1]{\texttt{#1}}
\begin{document}
\begin{center}{\Large\textbf{%s}}\end{center}

\begin{center}%s\end{center}

\textbf{Abstract.} %s

\textbf{Keywords:} %s.

%s
\end{document}
""" % (title or "", authors, (abstract or "").strip(), (keywords or "").strip(), body)

    tex = tex.replace("$^\\dagger$", "\\textsuperscript{†}")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        pre = os.path.join(tmp, base + "_word.tex")
        open(pre, "w", encoding="utf8").write(tex)
        cmd = ["pandoc", pre, "-f", "latex", "-t", "docx", "-o", os.path.abspath(out), "--citeproc",
               "--bibliography", os.path.join(HERE, "refs.bib"), "--number-sections",
               "--resource-path", HERE, "-M", "link-citations=true"]
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            keep = os.path.join(HERE, base + "_word_failed.tex")
            os.replace(pre, keep)
            sys.exit("pandoc failed; preprocessed source kept in " + keep)
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
