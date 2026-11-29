# Build docs/MANUAL.pdf from docs/MANUAL.md (Part I, reference) and docs/EXAMPLES.md
# (Part II, worked examples) with LuaLaTeX (TeX Live: lualatex, latexmk, Libertinus
# and DejaVu fonts). Uses only the Markdown standard library. Figures come from
# docs/figures (drawn by docs/run_examples.jl): an image alone in a paragraph becomes a
# figure, and an italic paragraph right after it its caption.
#
#   julia docs/build_pdf.jl            # writes docs/build/manual.tex and docs/MANUAL.pdf

using Markdown, Dates

const DOCS = @__DIR__
const BUILD = joinpath(DOCS, "build")

# ----------------------------------------------------------------------------- text

const TEXT_ESCAPES = Dict('\\' => "\\textbackslash{}", '{' => "\\{", '}' => "\\}",
                          '#' => "\\#", '$' => "\\\$", '%' => "\\%", '&' => "\\&",
                          '_' => "\\_", '~' => "\\textasciitilde{}",
                          '^' => "\\textasciicircum{}")
escape_text(s) = join(get(TEXT_ESCAPES, c, string(c)) for c in s)

# Inline code: escaped, with break points after _ , ( = ; so long names can wrap.
function escape_code(s)
    out = IOBuffer()
    for c in s
        print(out, get(TEXT_ESCAPES, c, string(c)))
        c in ('_', ',', '(', '=', ';', '/') && print(out, "\\allowbreak{}")
    end
    return String(take!(out))
end

plain_text(x::AbstractString) = x
plain_text(x::Markdown.Code) = x.code
plain_text(x::Union{Markdown.Bold,Markdown.Italic}) = plain_text(x.text)
plain_text(x::Markdown.Link) = plain_text(x.text)
plain_text(x::Markdown.LaTeX) = x.formula
plain_text(x::AbstractVector) = join(plain_text.(x))
plain_text(x) = ""

# Keep a number with its unit: a non-breaking space before %, dB and common units.
const UNIT_SPACE = r"(\d) (\\%|dB|nm|µm|mm|cm|m|fs|ps|s|min|h|W|kW|nJ|pJ|K|THz|rad)(?![\w])"
inline(io, x::AbstractString) = print(io, replace(escape_text(x),
    UNIT_SPACE => s"\1~\2"))
inline(io, x::Markdown.Code) = print(io, "\\code{", escape_code(x.code), "}")
inline(io, x::Markdown.Bold) = (print(io, "\\textbf{"); inline(io, x.text); print(io, "}"))
inline(io, x::Markdown.Italic) = (print(io, "\\emph{"); inline(io, x.text); print(io, "}"))
inline(io, x::Markdown.LaTeX) = print(io, "\$", x.formula, "\$")
inline(io, x::Markdown.LineBreak) = print(io, "\\\\\n")
function inline(io, x::Markdown.Link)
    print(io, "\\href{", replace(x.url, "%" => "\\%", "#" => "\\#"), "}{")
    inline(io, x.text)
    print(io, "}")
end
inline(io, x::AbstractVector) = foreach(y -> inline(io, y), x)
inline(io, x::Markdown.Image) =
    print(io, "\\includegraphics[max width=\\linewidth]{", figure_path(x.url), "}")
inline(io, x) = print(io, escape_text(string(x)))

# Figures are PNG files next to the Markdown (for GitHub); docs/run_examples.jl saves a
# vector PDF copy of each, which the PDF manual uses when it exists.
function figure_path(url)
    stem = splitext(url)[1]
    return isfile(joinpath(DOCS, stem * ".pdf")) ? stem * ".pdf" : url
end

# ---------------------------------------------------------------------------- blocks

strip_number(s) = replace(strip(s), r"^\d+\.\s+" => "")

function block(io, x::Markdown.Header{N}; tight=false) where {N}
    title = escape_text(strip_number(plain_text(x.text)))
    command = N <= 2 ? "section" : N == 3 ? "subsection" : "paragraph"
    print(io, "\\needspace{8\\baselineskip}\\", command, "{", title, "}\n\n")
end

function block(io, x::Markdown.Paragraph; tight=false)
    inline(io, x.content)
    print(io, tight ? "\n" : "\n\n")
end

function block(io, x::Markdown.Code; tight=false)
    environment = x.language == "julia" ? "JuliaCode" : x.language == "text" ? "Output" : "PlainCode"
    print(io, "\\begin{", environment, "}\n", rstrip(x.code), "\n\\end{", environment, "}\n\n")
end

function block(io, x::Markdown.List; tight=false)
    environment = x.ordered == -1 ? "itemize" : "enumerate"
    options = x.loose ? "" : "[nosep]"
    x.ordered > 1 && (options = "[nosep, start=$(x.ordered)]")
    print(io, "\\begin{", environment, "}", options, "\n")
    for item in x.items
        print(io, "\\item ")
        foreach(b -> block(io, b; tight=!x.loose), item)
    end
    print(io, "\\end{", environment, "}\n\n")
end

function block(io, x::Markdown.Table; tight=false)
    rows = x.rows
    ncol = length(rows[1])
    widths = [maximum(length(plain_text(row[j])) for row in rows) for j in 1:ncol]
    wide = widths .> 24
    any(wide) || (wide[end] = true)
    spec = join(w ? ">{\\raggedright\\arraybackslash}X" : "l" for w in wide)
    print(io, "\\begin{center}\\small\n\\begin{tabularx}{\\linewidth}{@{}", spec, "@{}}\n\\toprule\n")
    for (i, row) in enumerate(rows)
        cells = map(row) do cell
            buffer = IOBuffer()
            inline(buffer, cell)
            text = String(take!(buffer))
            i == 1 ? "\\textbf{" * text * "}" : text
        end
        print(io, join(cells, " & "), " \\\\\n")
        i == 1 && print(io, "\\midrule\n")
    end
    print(io, "\\bottomrule\n\\end{tabularx}\n\\end{center}\n\n")
end

function block(io, x::Markdown.BlockQuote; tight=false)
    print(io, "\\begin{quote}\n")
    foreach(b -> block(io, b), x.content)
    print(io, "\\end{quote}\n\n")
end

function block(io, x::Markdown.Admonition; tight=false)
    print(io, "\\begin{notebox}{", escape_text(isempty(x.title) ? x.category : x.title), "}\n")
    foreach(b -> block(io, b), x.content)
    print(io, "\\end{notebox}\n\n")
end

block(io, x::Markdown.LaTeX; tight=false) = print(io, "\\[\n", x.formula, "\n\\]\n\n")
block(io, x::Markdown.HorizontalRule; tight=false) = print(io, "\\medskip\\hrule\\medskip\n\n")
block(io, x; tight=false) = (inline(io, x); print(io, "\n\n"))

# -------------------------------------------------------------------------- document

"Split a parsed file into its H1 title, the blocks before the first H2, and the rest."
function split_document(md)
    content = md.content
    title = ""
    if !isempty(content) && content[1] isa Markdown.Header{1}
        title = replace(plain_text(content[1].text), r"\s+manual$"i => "")
        content = content[2:end]
    end
    first_section = findfirst(b -> b isa Markdown.Header, content)
    first_section === nothing && (first_section = length(content) + 1)
    return title, content[1:first_section-1], content[first_section:end]
end

"The only non-blank inline element of a paragraph if it has type `T`, else `nothing`."
function lone(x, T)
    x isa Markdown.Paragraph || return nothing
    items = filter(y -> !(y isa AbstractString && isempty(strip(y))), x.content)
    return length(items) == 1 && items[1] isa T ? items[1] : nothing
end

"An image alone in a paragraph is a figure; an italic paragraph after it is the caption."
function figure(io, image, caption)
    print(io, "\\par\\addvspace{4pt}\\noindent\\begin{minipage}{\\linewidth}\\centering\n")
    inline(io, image)
    print(io, "\n")
    if caption !== nothing
        print(io, "\\captionof{figure}{")
        inline(io, caption.text)
        print(io, "}\n")
    end
    print(io, "\\end{minipage}\\par\\addvspace{8pt}\n\n")
end

function render(blocks)
    io = IOBuffer()
    i = 1
    while i <= length(blocks)
        image = lone(blocks[i], Markdown.Image)
        if image === nothing
            block(io, blocks[i])
            i += 1
        else
            caption = i < length(blocks) ? lone(blocks[i+1], Markdown.Italic) : nothing
            figure(io, image, caption)
            i += caption === nothing ? 1 : 2
        end
    end
    return String(take!(io))
end


function git_description()
    repo = dirname(DOCS)
    commit = try
        readchomp(`git -C $repo rev-parse --short HEAD`)
    catch
        "unknown"
    end
    dirty = try        # changes to the sources; the PDF this script writes does not count
        !isempty(readchomp(`git -C $repo status --porcelain -- src docs ':(exclude)docs/MANUAL.pdf'`))
    catch
        false
    end
    return commit * (dirty ? " with local changes" : "")
end

const PREAMBLE = raw"""
\documentclass[11pt,letterpaper]{article}
\usepackage[margin=1in,headheight=14pt]{geometry}
\usepackage{fontspec}
\usepackage{unicode-math}
\directlua{
  luaotfload.add_fallback("textfallback",
    {"file:DejaVuSans.ttf:mode=node;", "file:STIXTwoMath-Regular.otf:mode=node;"})
  luaotfload.add_fallback("monofallback",
    {"file:DejaVuSans.ttf:mode=node;", "file:STIXTwoMath-Regular.otf:mode=node;"})
}
\setmainfont{LibertinusSerif}[Extension=.otf, UprightFont=*-Regular, BoldFont=*-Bold,
  ItalicFont=*-Italic, BoldItalicFont=*-BoldItalic, RawFeature={fallback=textfallback}]
\setsansfont{LibertinusSans}[Extension=.otf, UprightFont=*-Regular, BoldFont=*-Bold,
  ItalicFont=*-Italic, RawFeature={fallback=textfallback}]
\setmonofont{DejaVuSansMono}[Extension=.ttf, UprightFont=*, BoldFont=*-Bold,
  ItalicFont=*-Oblique, BoldItalicFont=*-BoldOblique, Scale=MatchLowercase,
  RawFeature={fallback=monofallback}]
\setmathfont{LibertinusMath-Regular.otf}
\usepackage{microtype}
\usepackage{needspace}
\setlength{\emergencystretch}{3em}
\tolerance=2000
\usepackage[dvipsnames]{xcolor}
\definecolor{accent}{RGB}{28,74,122}
\definecolor{codebg}{RGB}{245,247,250}
\definecolor{kw}{RGB}{136,30,110}
\definecolor{comment}{RGB}{96,110,118}
\definecolor{string}{RGB}{24,110,52}
\usepackage{booktabs,tabularx,array}
\usepackage{enumitem}
\setlist{leftmargin=*, itemsep=2pt}
\usepackage{piton}
\NewPitonLanguage{Julia}{
  morekeywords={abstract,baremodule,begin,break,catch,const,continue,do,else,elseif,
    end,export,false,finally,for,function,global,if,import,in,let,local,macro,module,
    mutable,nothing,quote,return,struct,true,try,using,while,where},
  sensitive=true, morecomment=[l]\#, morestring=[b]"}
\SetPitonStyle[Julia]{Keyword = \color{kw}\bfseries, Comment = \color{comment}\itshape,
  String = \color{string}, Number = }
\definecolor{outbg}{RGB}{250,249,243}
\PitonOptions{break-lines, splittable=3, font-command=\ttfamily\small,
  end-of-broken-line={}, continuation-symbol={\color{comment}$\hookrightarrow$\,},
  left-margin=0.6em}
\NewPitonEnvironment{JuliaCode}{}
  {\par\addvspace{5pt}\PitonOptions{language=Julia, background-color=codebg}}
  {\par\addvspace{5pt}}
\NewPitonEnvironment{PlainCode}{}
  {\par\addvspace{5pt}\PitonOptions{language=verbatim, background-color=codebg}}
  {\par\addvspace{5pt}}
\NewPitonEnvironment{Output}{}
  {\par\addvspace{2pt}\PitonOptions{language=verbatim, background-color=outbg,
   font-command=\ttfamily\footnotesize}}
  {\par\addvspace{6pt}}
\usepackage{graphicx}
\usepackage[export]{adjustbox}
\graphicspath{{../}}
\usepackage{caption}
\captionsetup{font=small, labelfont={sf,bf}, labelsep=period, skip=3pt, hypcap=false}
\usepackage[most]{tcolorbox}
\newtcolorbox{notebox}[1]{colback=codebg, colframe=accent!60, boxrule=0.6pt,
  arc=2pt, fonttitle=\sffamily\bfseries, title=#1}
\newcommand{\code}[1]{\texttt{#1}}
\usepackage{titlesec}
\titleformat{\section}{\sffamily\Large\bfseries\color{accent}}{\thesection}{0.7em}{}
\titleformat{\subsection}{\sffamily\large\bfseries\color{accent}}{\thesubsection}{0.6em}{}
\titleformat{\part}[display]{\sffamily\bfseries\color{accent}\centering}
  {\Large Part \thepart}{0.6em}{\Huge}
\titlespacing*{\section}{0pt}{16pt plus 4pt minus 2pt}{6pt plus 2pt}
\makeatletter\@addtoreset{section}{part}\makeatother
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\sffamily\small\color{comment}PulsePropagation v1}
\fancyhead[R]{\sffamily\small\color{comment}\rightmark}
\fancyfoot[C]{\sffamily\small\thepage}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\sectionmark}[1]{\markright{#1}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 1pt}
\usepackage[hidelinks]{hyperref}
\hypersetup{colorlinks=true, linkcolor=accent, urlcolor=accent,
  pdftitle={PulsePropagation v1: manual and worked examples}}
\usepackage{bookmark}
\setcounter{tocdepth}{1}
\usepackage{tocloft}
\setlength{\cftbeforesecskip}{2.5pt}
\setlength{\cftbeforepartskip}{12pt}
\renewcommand{\cftsecfont}{\normalfont}
\renewcommand{\cftsecpagefont}{\normalfont}
\renewcommand{\cftpartfont}{\sffamily\bfseries\color{accent}}
\renewcommand{\cftpartpagefont}{\sffamily\bfseries\color{accent}}
\renewcommand{\cfttoctitlefont}{\sffamily\Large\bfseries\color{accent}}
"""

function build()
    manual_text = read(joinpath(DOCS, "MANUAL.md"), String)
    examples_text = read(joinpath(DOCS, "EXAMPLES.md"), String)
    manual = Markdown.parse(manual_text)
    examples = Markdown.parse(examples_text)
    title, intro, reference = split_document(manual)
    examples_title, examples_intro, worked = split_document(examples)

    io = IOBuffer()
    print(io, PREAMBLE, "\\begin{document}\n\\pagenumbering{Alph}\n")
    print(io, """
    \\begin{titlepage}
    \\vspace*{0.18\\textheight}
    {\\sffamily\\color{accent}\\fontsize{30}{36}\\selectfont\\bfseries $(escape_text(title))\\par}
    \\vspace{10pt}
    {\\sffamily\\Large Manual and worked examples\\par}
    \\vspace{6pt}
    {\\sffamily\\large FastDifferentiableMMNLO.jl\\par}
    \\vspace{28pt}
    \\begin{minipage}{0.86\\linewidth}
    $(render(intro))\\end{minipage}
    \\vfill
    {\\sffamily\\small\\color{comment} Version 1, built $(Dates.format(today(), "d U yyyy")) from commit $(escape_text(git_description())).\\par}
    \\end{titlepage}
    \\pagenumbering{roman}
    {\\setlength{\\parskip}{1pt}\\tableofcontents}
    \\clearpage
    \\pagenumbering{arabic}
    \\part{Reference}
    """)
    print(io, render(reference))
    print(io, "\\clearpage\n\\part{", escape_text(examples_title), "}\n")
    print(io, render(examples_intro), render(worked))
    print(io, "\\end{document}\n")

    mkpath(BUILD)
    tex = joinpath(BUILD, "manual.tex")
    write(tex, String(take!(io)))
    cd(BUILD) do
        run(`latexmk -lualatex -interaction=nonstopmode -halt-on-error -file-line-error -quiet manual.tex`)
    end
    cp(joinpath(BUILD, "manual.pdf"), joinpath(DOCS, "MANUAL.pdf"); force=true)
    println("wrote ", joinpath(DOCS, "MANUAL.pdf"))
end

build()
