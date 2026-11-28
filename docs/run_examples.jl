# Run the complete examples of the manual: every ```julia block in docs/MANUAL.md
# and docs/EXAMPLES.md whose first line starts with `using PulsePropagation`. Each
# runs in a fresh module of one Julia process; the script prints their output and a
# summary with status and wall time, and exits nonzero if any example fails.
#
#   julia -t auto --project=test docs/run_examples.jl             # all examples
#   julia -t auto --project=test docs/run_examples.jl 3 12        # EXAMPLES.md sections 3 and 12
#   julia -t auto --project=test docs/run_examples.jl "quick"     # titles containing "quick"

using Printf

struct Example
    file::String
    line::Int
    title::String
    code::String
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
            if !isempty(body) && startswith(body[1], "using PulsePropagation")
                push!(examples, Example(file, i, title, join(body, "\n")))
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

load_seconds = @elapsed @eval using PulsePropagation
@printf("PulsePropagation loaded in %.1f s; %d threads; %d examples\n",
        load_seconds, Threads.nthreads(), length(examples))

results = Tuple{Example,Bool,Float64}[]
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
    push!(results, (example, ok, seconds))
    @printf("--> %s in %.1f s\n", ok ? "passed" : "FAILED", seconds)
    flush(stdout)
end

println("\n", "="^88, "\nSummary\n", "="^88)
for (example, ok, seconds) in results
    @printf("%-6s %7.1f s  %s:%d  %s\n", ok ? "pass" : "FAIL", seconds, example.file,
            example.line, example.title)
end
@printf("total %.1f min\n", sum(r[3] for r in results) / 60)
all(r[2] for r in results) || exit(1)
