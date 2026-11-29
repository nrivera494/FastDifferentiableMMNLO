# Run the complete examples of the manual: every ```julia block in docs/MANUAL.md
# and docs/EXAMPLES.md whose first line starts with `using PulsePropagation`. Each
# runs in a fresh module of one Julia process; the script prints their output and a
# summary with status and wall time, and exits nonzero if any example fails.
#
# A ```julia block that starts with `using PyPlot` right after an example, in the same
# section, makes that example's figure. It runs in the example's module with
# docs/figures as the working directory, so the PNG it saves lands there; the runner
# saves a PDF copy of the figure next to it for the PDF manual. Figures need PyPlot:
# the notebooks' environment has it; in an environment without it they are skipped.
#
#   julia -t auto --project=example_notebooks docs/run_examples.jl        # all, with figures
#   julia -t auto --project=test docs/run_examples.jl                      # all, no figures
#   julia -t auto --project=example_notebooks docs/run_examples.jl 3 12    # sections 3 and 12
#   julia -t auto --project=example_notebooks docs/run_examples.jl "quick" # titles with "quick"

using Printf

struct Example
    file::String
    line::Int
    title::String
    code::String
    plot::String        # figure block, or "" if the example has none
    plot_line::Int
end

function collect_examples(file)
    lines = readlines(joinpath(@__DIR__, file))
    examples = Example[]
    title = ""
    i = 1
    while i <= length(lines)
        line = lines[i]
        startswith(line, "#") && (title = strip(lstrip(line, '#')))
        if strip(line) == "```julia"
            stop = findnext(l -> strip(l) == "```", lines, i + 1)
            stop === nothing && error("$file:$i: unterminated code block")
            body = lines[i+1:stop-1]
            first_line = isempty(body) ? "" : body[1]
            if startswith(first_line, "using PulsePropagation")
                push!(examples, Example(file, i, title, join(body, "\n"), "", 0))
            elseif startswith(first_line, "using PyPlot")
                if isempty(examples) || examples[end].title != title || !isempty(examples[end].plot)
                    error("$file:$i: a figure block must follow its example, in the same section")
                end
                e = examples[end]
                examples[end] = Example(e.file, e.line, e.title, e.code, join(body, "\n"), i)
            end
            i = stop
        end
        i += 1
    end
    return examples
end

function selected(example, args)
    isempty(args) && return true
    for arg in args
        if all(isdigit, arg)
            example.file == "EXAMPLES.md" && startswith(example.title, arg * ".") && return true
        elseif occursin(lowercase(arg), lowercase(example.title))
            return true
        end
    end
    return false
end

examples = filter(e -> selected(e, ARGS),
                  vcat(collect_examples("MANUAL.md"), collect_examples("EXAMPLES.md")))
isempty(examples) && error("No example matches $(ARGS).")

const FIGURES = joinpath(@__DIR__, "figures")
const PLOTS = Base.find_package("PyPlot") !== nothing
if PLOTS
    ENV["MPLBACKEND"] = "Agg"                    # draw to files only
    @eval using PyPlot
end
if PLOTS                                         # a separate statement: PyPlot is loaded now
    PyPlot.rc("font", size=8.5)
    PyPlot.rc("axes", titlesize=8.5, labelsize=8.5)
    PyPlot.rc("legend", fontsize=7.5, frameon=false)
    PyPlot.rc("savefig", dpi=200)
    mkpath(FIGURES)
end

load_seconds = @elapsed @eval using PulsePropagation
@printf("PulsePropagation loaded in %.1f s; %d threads; %d examples; figures %s\n",
        load_seconds, Threads.nthreads(), length(examples),
        PLOTS ? "in docs/figures" : "skipped (PyPlot is not in this environment)")

results = Tuple{Example,Bool,Float64,String}[]
for (k, example) in enumerate(examples)
    println("\n", "="^88)
    @printf("[%d/%d] %s:%d  %s\n", k, length(examples), example.file, example.line, example.title)
    println("="^88)
    flush(stdout)
    sandbox = Module(Symbol("Example", k))
    ok = true
    seconds = @elapsed try
        include_string(sandbox, example.code, "$(example.file):$(example.line)")
    catch err
        ok = false
        showerror(stdout, err, catch_backtrace())
        println()
    end
    @printf("--> %s in %.1f s\n", ok ? "passed" : "FAILED", seconds)
    figure = ""
    if ok && PLOTS && !isempty(example.plot)
        started = time()
        plot_seconds = @elapsed try
            cd(FIGURES) do
                include_string(sandbox, example.plot, "$(example.file):$(example.plot_line)")
            end
            saved = filter(readdir(FIGURES)) do name
                endswith(name, ".png") && mtime(joinpath(FIGURES, name)) >= started
            end
            length(saved) == 1 || error("the figure block saved $(length(saved)) PNG files, not one")
            PyPlot.savefig(joinpath(FIGURES, replace(saved[1], r"\.png$" => ".pdf")))
            figure = saved[1]
        catch err
            ok = false
            showerror(stdout, err, catch_backtrace())
            println()
        finally
            PyPlot.close("all")
            sys = PyPlot.PyCall.pyimport("sys")         # Python warnings go out now, here
            sys.stdout.flush()
            sys.stderr.flush()
        end
        @printf("    figure %s in %.1f s\n", isempty(figure) ? "FAILED" : figure, plot_seconds)
    end
    push!(results, (example, ok, seconds, figure))
    flush(stdout)
end

println("\n", "="^88, "\nSummary\n", "="^88)
for (example, ok, seconds, figure) in results
    @printf("%-6s %7.1f s  %s:%d  %s%s\n", ok ? "pass" : "FAIL", seconds, example.file,
            example.line, example.title, isempty(figure) ? "" : "  [$figure]")
end
@printf("total %.1f min\n", sum(r[3] for r in results) / 60)
all(r[2] for r in results) || exit(1)
