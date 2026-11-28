# Run the example notebooks and write a timing report.
#
#   julia example_notebooks/run_notebooks.jl [options] [notebook names...]
#
# Options
#   --size smoke|demo|full  problem size, passed to the notebooks as PP_NOTEBOOK_SIZE (default smoke)
#   --threads N             Julia threads per notebook (default min(Sys.CPU_THREADS, 8))
#   --execute               execute the notebooks with Jupyter nbconvert into executed_<size>/ instead of
#                           running their code cells as a script
#   --jupyter PATH          jupyter executable (default: `jupyter` on the PATH, else the one of IJulia's Conda)
#   --kernel NAME           Jupyter kernel for --execute (default julia-1.12)
#   --timeout SECONDS       stop a notebook after this long (default: no limit)
#   --report-only           rebuild run_report_<size>.md from the stored summaries without running anything
#   --list                  print the notebook names and exit
#
# Notebook names are paths relative to example_notebooks without .ipynb, for example `soliton_jitter` or
# `cpu_versions/manymode_prop_cpu`; without names all ten notebooks run, one after the other.
#
# Script mode writes the code cells of each notebook to run_logs/<size>/<name>.jl and runs them in a fresh
#     julia --project=<example_notebooks> --startup-file=no -t N
# process started in the notebook's folder, with PP_NOTEBOOK_SIZE, PP_NOTEBOOK_DIR and MPLBACKEND=Agg set.
# The cells are evaluated with the soft-scope rules of Jupyter (REPL.softscope), so top-level loops behave as
# in the notebook. Output goes to run_logs/<size>/<name>.log.
#
# --execute runs `jupyter nbconvert --to notebook --execute` with the same environment variables (and
# JULIA_NUM_THREADS = N) and writes executed_<size>/<name>.ipynb; cells that raise make the run fail.
#
# Every run stores run_logs/<size>/<name>.toml (status, wall time, the notebook's `RESULT key = value`
# lines), and run_report_<size>.md is rebuilt from all stored summaries of that size.

using Pkg
Pkg.activate(@__DIR__; io=devnull)
using Dates, JSON, Printf
import TOML

const HERE = @__DIR__
const NOTEBOOKS = [
    "step_index_squeezing",
    "squeezing_spectral_filter",
    "soliton_jitter",
    "om4_1030",
    "birefringent_mm_soliton",
    "cpu_versions/cp_decomp_modecount_cpu",
    "cpu_versions/cp_decomposition_30mode_soliton_cpu",
    "cpu_versions/full_field_vs_cp_modal_cpu",
    "cpu_versions/manymode_prop_cpu",
    "cpu_versions/stochastic_example_cpu",
]

function parse_arguments(args)
    options = Dict{String,Any}("size" => "smoke", "threads" => min(Sys.CPU_THREADS, 8),
                               "execute" => false, "jupyter" => nothing, "kernel" => "julia-1.12",
                               "timeout" => Inf, "names" => String[], "report_only" => false)
    index = 1
    while index <= length(args)
        argument = args[index]
        if argument == "--execute"
            options["execute"] = true
        elseif argument == "--report-only"
            options["report_only"] = true
        elseif argument == "--list"
            foreach(println, NOTEBOOKS)
            exit(0)
        elseif argument in ("--size", "--threads", "--jupyter", "--kernel", "--timeout")
            index += 1
            index <= length(args) || error("$argument needs a value")
            key, value = argument[3:end], args[index]
            options[key] = key == "threads" ? parse(Int, value) :
                           key == "timeout" ? parse(Float64, value) : value
        elseif startswith(argument, "--")
            error("unknown option $argument (see the header of run_notebooks.jl)")
        else
            push!(options["names"], replace(argument, r"\.ipynb$" => ""))
        end
        index += 1
    end
    options["size"] in ("smoke", "demo", "full") || error("--size must be smoke, demo or full")
    for name in options["names"]
        name in NOTEBOOKS || error("unknown notebook $name; --list shows the names")
    end
    return options
end

function find_jupyter(requested)
    requested === nothing || return requested
    found = Sys.which("jupyter")
    found === nothing || return found
    arch = Sys.ARCH === :aarch64 ? "aarch64" : string(Sys.ARCH)
    for candidate in (joinpath(homedir(), ".julia", "conda", "3", arch, "bin", "jupyter"),
                      joinpath(homedir(), ".julia", "conda", "3", "bin", "jupyter"))
        isfile(candidate) && return candidate
    end
    error("jupyter not found; pass --jupyter PATH")
end

"Code cells of a notebook, in order."
function code_cells(path)
    notebook = JSON.parsefile(path)
    cells = String[]
    for cell in notebook["cells"]
        cell["cell_type"] == "code" || continue
        source = cell["source"]
        push!(cells, source isa AbstractVector ? join(source) : String(source))
    end
    return cells
end

function write_script(path, cells, name)
    open(path, "w") do io
        println(io, "# Code cells of $name.ipynb, extracted by run_notebooks.jl")
        for (index, cell) in enumerate(cells)
            println(io, "\n# ---- cell $index ----")
            println(io, cell)
        end
    end
    return path
end

"`RESULT key = value` lines of a text, as key => value strings."
function result_lines(text)
    results = Dict{String,String}()
    for line in split(text, '\n')
        m = match(r"^RESULT\s+(.+?)\s+=\s+(.*)$", strip(line))
        m === nothing || (results[m.captures[1]] = m.captures[2])
    end
    return results
end

"Output text and error count of an executed notebook."
function notebook_outputs(path)
    notebook = JSON.parsefile(path)
    text, errors = IOBuffer(), String[]
    for cell in notebook["cells"]
        cell["cell_type"] == "code" || continue
        for output in get(cell, "outputs", [])
            kind = output["output_type"]
            if kind == "stream"
                body = output["text"]
                print(text, body isa AbstractVector ? join(body) : body)
            elseif kind == "error"
                push!(errors, string(output["ename"], ": ", first(string(output["evalue"]), 400)))
            end
        end
    end
    return String(take!(text)), errors
end

"Run `command` with output to `log`; stop it after `timeout` seconds. Returns (status, seconds)."
function timed_run(command, log, timeout)
    started = time()
    status = open(log, "w") do io
        process = run(pipeline(command; stdout=io, stderr=io); wait=false)
        while process_running(process)
            if time() - started > timeout
                kill(process)
                sleep(2)
                process_running(process) && kill(process, Base.SIGKILL)
                wait(process)
                return "timeout"
            end
            sleep(0.5)
        end
        wait(process)
        return success(process) ? "pass" : "FAIL"
    end
    return status, time() - started
end

function tail(path; lines=25)
    isfile(path) || return ""
    content = split(read(path, String), '\n')
    return join(content[max(1, end - lines):end], '\n')
end

function run_notebook(name, options)
    size, threads = options["size"], options["threads"]
    notebook = joinpath(HERE, name * ".ipynb")
    isfile(notebook) || error("missing $notebook")
    directory = dirname(notebook)
    logdir = joinpath(HERE, "run_logs", size, dirname(name))
    mkpath(logdir)
    stem = joinpath(logdir, basename(name))
    log = stem * ".log"
    environment = Dict("PP_NOTEBOOK_SIZE" => size, "PP_NOTEBOOK_DIR" => directory,
                       "MPLBACKEND" => "Agg", "JULIA_NUM_THREADS" => string(threads))
    load_start = Sys.loadavg()[1]
    started = now()
    if options["execute"]
        mode = "nbconvert"
        outdir = joinpath(HERE, "executed_$size", dirname(name))
        mkpath(outdir)
        output = joinpath(outdir, basename(name) * ".ipynb")
        rm(output; force=true)
        command = `$(options["jupyter"]) nbconvert --to notebook --execute
                   --ExecutePreprocessor.kernel_name=$(options["kernel"])
                   --ExecutePreprocessor.timeout=-1 --allow-errors
                   --output-dir $outdir --output $(basename(name)) $notebook`
        status, seconds = timed_run(Cmd(addenv(command, environment); dir=directory), log, options["timeout"])
        results, errors = Dict{String,String}(), String[]
        if isfile(output)
            text, errors = notebook_outputs(output)
            results = result_lines(text)
            status == "pass" && !isempty(errors) && (status = "FAIL")
        elseif status == "pass"
            status = "FAIL"
        end
        detail = isempty(errors) ? (status == "pass" ? "" : tail(log)) : join(errors, "\n")
    else
        mode = "script"
        script = write_script(stem * ".jl", code_cells(notebook), name)
        julia = Base.julia_cmd()
        command = `$julia --project=$HERE --startup-file=no -t $threads
                   -e "import REPL; Base.include(REPL.softscope, Main, popfirst!(ARGS))" $script`
        status, seconds = timed_run(Cmd(addenv(command, environment); dir=directory), log, options["timeout"])
        results = result_lines(read(log, String))
        detail = status == "pass" ? "" : tail(log)
    end
    summary = Dict{String,Any}(
        "name" => name, "size" => size, "mode" => mode, "status" => status,
        "seconds" => round(seconds; digits=1), "threads" => threads,
        "started" => string(started), "finished" => string(now()),
        "load_start" => round(load_start; digits=2), "load_end" => round(Sys.loadavg()[1]; digits=2),
        "log" => relpath(log, HERE), "results" => results, "detail" => detail)
    open(io -> TOML.print(io, summary; sorted=true), stem * ".toml", "w")
    return summary
end

format_seconds(s) = s < 60 ? @sprintf("%.1f s", s) : s < 3600 ? @sprintf("%.1f min", s / 60) :
                    @sprintf("%.2f h", s / 3600)

function machine_description()
    cpu = Sys.cpu_info()
    model = isempty(cpu) ? "unknown CPU" : strip(cpu[1].model)
    # Sys.CPU_THREADS counts only the performance cores on Apple silicon
    return @sprintf("%s, %d cores (Sys.CPU_THREADS = %d), %.0f GB memory, Julia %s, %s", model, length(cpu),
                    Sys.CPU_THREADS, Sys.total_memory() / 2^30, VERSION, Sys.KERNEL)
end

function write_report(size)
    directory = joinpath(HERE, "run_logs", size)
    summaries = Dict{String,Any}[]
    for name in NOTEBOOKS
        path = joinpath(directory, name * ".toml")
        isfile(path) && push!(summaries, TOML.parsefile(path))
    end
    report = joinpath(HERE, "run_report_$size.md")
    open(report, "w") do io
        println(io, "# Example notebooks: `$size` runs\n")
        println(io, "Written by `run_notebooks.jl` on ", Dates.format(now(), "yyyy-mm-dd HH:MM"), ". Machine: ",
                machine_description(), ". Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=$size`; ",
                "`script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. ",
                "The load average (1 min) at the start and end of each run shows how busy the machine was.\n")
        println(io, "| notebook | mode | status | wall time | threads | load start/end | started |")
        println(io, "|---|---|---|---|---|---|---|")
        total = 0.0
        for s in summaries
            total += s["seconds"]
            println(io, "| `", s["name"], "` | ", s["mode"], " | ", s["status"] == "pass" ? "pass" : "**" * s["status"] * "**",
                    " | ", format_seconds(s["seconds"]), " | ", s["threads"], " | ",
                    @sprintf("%.1f / %.1f", s["load_start"], s["load_end"]), " | ", first(s["started"], 16), " |")
        end
        println(io, "\nTotal wall time: ", format_seconds(total), " for ", length(summaries), " notebook",
                length(summaries) == 1 ? "" : "s", ".")
        missing_names = [n for n in NOTEBOOKS if !any(s -> s["name"] == n, summaries)]
        isempty(missing_names) || println(io, "\nNot run at this size: ", join(("`$n`" for n in missing_names), ", "), ".")
        println(io, "\n## Key results\n")
        println(io, "The `RESULT` lines that each notebook prints at its end.\n")
        for s in summaries
            println(io, "### `", s["name"], "`\n")
            results = s["results"]
            if isempty(results)
                println(io, "(none)\n")
            else
                for key in sort(collect(keys(results)))
                    println(io, "- `", key, "` = ", results[key])
                end
                println(io)
            end
            if s["status"] != "pass" && !isempty(s["detail"])
                println(io, "Failure (end of the log, `", s["log"], "`):\n\n```\n", s["detail"], "\n```\n")
            end
        end
    end
    return report
end

function main(args)
    options = parse_arguments(args)
    options["execute"] && (options["jupyter"] = find_jupyter(options["jupyter"]))
    if options["report_only"]
        println("report: ", write_report(options["size"]))
        return 0
    end
    names = isempty(options["names"]) ? NOTEBOOKS : options["names"]
    println("size ", options["size"], ", ", options["threads"], " threads, ",
            options["execute"] ? "nbconvert ($(options["jupyter"]))" : "script", " mode, ", length(names), " notebooks")
    failures = 0
    for name in names
        print(rpad(name, 52)); flush(stdout)
        summary = run_notebook(name, options)
        failures += summary["status"] == "pass" ? 0 : 1
        println(rpad(summary["status"], 8), format_seconds(summary["seconds"]))
        write_report(options["size"])
    end
    println("report: ", write_report(options["size"]))
    return failures
end

exit(main(ARGS) == 0 ? 0 : 1)
