# Ускорение и эффективность умножения на K и C_b.
#
# S = T_{1×1} / T_{p×t},  E = S / (p t).
# Время — total_s, медиана кругов из CSV замера.
#
#   julia docs/bend-time-speedup.jl
#   julia docs/bend-time-speedup.jl results/bend-time-72432.csv docs/bend-time-speedup.svg
#
# Второй файл, docs/bend-time-layouts.svg: столбцы S для K при N=256,
# схемы с одним и тем же числом ядер.

const CELLS = (64, 128, 256)
const CELL_COLOR = Dict(64 => "#2166ac", 128 => "#1a9850", 256 => "#d73027")

struct Row
    operator::String
    np::Int
    threads::Int
    cells::Int
    total_s::Float64
end

function read_rows(path)
    lines = readlines(path)
    rows = Row[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        part = split(line, ',')
        push!(rows, Row(part[1], parse(Int, part[2]), parse(Int, part[3]), parse(Int, part[4]), parse(Float64, part[12])))
    end
    rows
end

function baseline(rows, operator, cells)
    hit = findfirst(row -> row.operator == operator && row.cells == cells && row.np == 1 && row.threads == 1, rows)
    hit === nothing && error("нет замера 1×1 для $operator, N=$cells")
    rows[hit].total_s
end

"Точки (ядра, S, E). Режим :ranks — один поток на ранг, :threads — один ранг."
function series(rows, operator, cells, mode)
    t0 = baseline(rows, operator, cells)
    points = Tuple{Int,Float64,Float64}[]
    for row in rows
        row.operator == operator && row.cells == cells || continue
        ranks = mode == :ranks && row.threads == 1
        threads = mode == :threads && row.np == 1
        ranks || threads || continue
        cores = row.np * row.threads
        speedup = t0 / row.total_s
        push!(points, (cores, speedup, speedup / cores))
    end
    sort!(points, by = first)
    points
end

function xml(text)
    replace(string(text), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
end

function polyline(points, color, dash)
    coords = join(("$(x),$(y)" for (x, y) in points), " ")
    dashattr = dash === nothing ? "" : " stroke-dasharray=\"$dash\""
    "<polyline fill=\"none\" stroke=\"$color\" stroke-width=\"2\"$dashattr points=\"$coords\"/>"
end

function circles(points, color)
    join(("<circle cx=\"$x\" cy=\"$y\" r=\"3.2\" fill=\"$color\"/>" for (x, y) in points), "")
end

struct Panel
    x0::Float64
    y0::Float64
    width::Float64
    height::Float64
    ymin::Float64
    ymax::Float64
    title::String
end

function mapx(panel, cores)
    panel.x0 + (cores - 1) / 31 * panel.width
end

function mapy(panel, value)
    panel.y0 + panel.height - (value - panel.ymin) / (panel.ymax - panel.ymin) * panel.height
end

function draw_panel(io, panel, rows, operator, speedup)
    ymax = speedup ? 32.0 : 1.05
    panel = Panel(panel.x0, panel.y0, panel.width, panel.height, 0.0, ymax, panel.title)
    ylabel = speedup ? "ускорение S" : "эффективность E"
    title = panel.title == "C_b" ? "C<tspan baseline-shift=\"sub\" font-size=\"11\">b</tspan>" : xml(panel.title)
    println(io, "<text x=\"$(panel.x0)\" y=\"$(panel.y0 - 14)\" font-size=\"15\" font-weight=\"600\">$title</text>")
    lx = panel.x0 - 48
    ly = panel.y0 + panel.height / 2
    println(io, "<text font-size=\"13\" text-anchor=\"middle\" transform=\"translate($lx,$ly) rotate(-90)\">$(xml(ylabel))</text>")
    println(io, "<text x=\"$(panel.x0 + panel.width / 2)\" y=\"$(panel.y0 + panel.height + 36)\" font-size=\"13\" text-anchor=\"middle\">ядра, pt</text>")
    println(io, "<rect x=\"$(panel.x0)\" y=\"$(panel.y0)\" width=\"$(panel.width)\" height=\"$(panel.height)\" fill=\"#fbfbfb\" stroke=\"#d0d5dd\"/>")
    for tick in (1, 8, 16, 24, 32)
        x = mapx(panel, tick)
        println(io, "<line x1=\"$x\" y1=\"$(panel.y0)\" x2=\"$x\" y2=\"$(panel.y0 + panel.height)\" stroke=\"#e6e8ec\"/>")
        println(io, "<text x=\"$x\" y=\"$(panel.y0 + panel.height + 16)\" font-size=\"12\" text-anchor=\"middle\">$tick</text>")
    end
    ytics = speedup ? (0, 8, 16, 24, 32) : (0.0, 0.25, 0.5, 0.75, 1.0)
    for tick in ytics
        y = mapy(panel, tick)
        label = speedup ? string(Int(tick)) : string(tick)
        println(io, "<line x1=\"$(panel.x0)\" y1=\"$y\" x2=\"$(panel.x0 + panel.width)\" y2=\"$y\" stroke=\"#e6e8ec\"/>")
        println(io, "<text x=\"$(panel.x0 - 8)\" y=\"$(y + 4)\" font-size=\"12\" text-anchor=\"end\">$label</text>")
    end
    ideal = [(mapx(panel, cores), mapy(panel, speedup ? Float64(cores) : 1.0)) for cores in 1:32]
    println(io, polyline(ideal, "#98a2b3", "5 4"))
    for cells in CELLS, mode in (:ranks, :threads)
        raw = series(rows, operator, cells, mode)
        mapped = [(mapx(panel, cores), mapy(panel, speedup ? value : efficiency)) for (cores, value, efficiency) in raw]
        color = CELL_COLOR[cells]
        dash = mode == :threads ? "6 4" : nothing
        println(io, polyline(mapped, color, dash))
        println(io, circles(mapped, color))
    end
end

function write_figure(rows, path)
    width, height = 1080, 820
    open(path, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8"?>""")
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(io, """<rect width="100%" height="100%" fill="white"/>""")
        println(io, """<g font-family="DejaVu Sans, Liberation Sans, sans-serif" fill="#172033">""")
        panels = [
            (Panel(100, 42, 400, 270, 0, 32, "K"), "bending", true),
            (Panel(610, 42, 400, 270, 0, 1.05, "K"), "bending", false),
            (Panel(100, 400, 400, 270, 0, 32, "C_b"), "viscous", true),
            (Panel(610, 400, 400, 270, 0, 1.05, "C_b"), "viscous", false),
        ]
        for (panel, operator, speedup) in panels
            draw_panel(io, panel, rows, operator, speedup)
        end
        legend_y = 760
        x = 100.0
        for cells in CELLS
            color = CELL_COLOR[cells]
            println(io, "<line x1=\"$x\" y1=\"$legend_y\" x2=\"$(x + 28)\" y2=\"$legend_y\" stroke=\"$color\" stroke-width=\"2\"/>")
            println(io, "<text x=\"$(x + 34)\" y=\"$(legend_y + 4)\" font-size=\"13\">N = $cells</text>")
            x += 110
        end
        println(io, "<line x1=\"$x\" y1=\"$legend_y\" x2=\"$(x + 28)\" y2=\"$legend_y\" stroke=\"#172033\" stroke-width=\"2\"/>")
        println(io, "<text x=\"$(x + 34)\" y=\"$(legend_y + 4)\" font-size=\"13\">ранги, 1 поток</text>")
        x += 170
        println(io, "<line x1=\"$x\" y1=\"$legend_y\" x2=\"$(x + 28)\" y2=\"$legend_y\" stroke=\"#172033\" stroke-width=\"2\" stroke-dasharray=\"6 4\"/>")
        println(io, "<text x=\"$(x + 34)\" y=\"$(legend_y + 4)\" font-size=\"13\">потоки, 1 ранг</text>")
        x += 190
        println(io, "<line x1=\"$x\" y1=\"$legend_y\" x2=\"$(x + 28)\" y2=\"$legend_y\" stroke=\"#98a2b3\" stroke-width=\"2\" stroke-dasharray=\"5 4\"/>")
        println(io, "<text x=\"$(x + 34)\" y=\"$(legend_y + 4)\" font-size=\"13\">идеал</text>")
        println(io, "</g></svg>")
    end
end

function measured_speedup(rows, np, threads)
    t0 = baseline(rows, "bending", 256)
    hit = findfirst(row -> row.operator == "bending" && row.cells == 256 && row.np == np && row.threads == threads, rows)
    hit === nothing && error("нет замера $(np)×$threads для K, N=256")
    t0 / rows[hit].total_s
end

function comma1(value)
    tenths = round(Int, value * 10)
    string(tenths ÷ 10, ",", tenths % 10)
end

"Столбцы S при N=256. В панели одно число ядер, схемы упорядочены по убыванию числа рангов."
function write_layouts(rows, path)
    groups = [
        (16, [(16, 1), (8, 2), (4, 4), (2, 8), (1, 16)]),
        (32, [(32, 1), (4, 8), (2, 16), (1, 32)]),
    ]
    width, height = 920, 460
    ymax = 28.0
    open(path, "w") do io
        println(io, """<?xml version="1.0" encoding="UTF-8"?>""")
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(io, """<rect width="100%" height="100%" fill="white"/>""")
        println(io, """<g font-family="DejaVu Sans, Liberation Sans, sans-serif" fill="#172033">""")
        println(io, """<text x="460" y="22" font-size="15" font-weight="600" text-anchor="middle">K, N = 256</text>""")
        for (panel, (cores, schemes)) in enumerate(groups)
            x0 = panel == 1 ? 90.0 : 500.0
            y0, pw, ph = 70.0, 370.0, 300.0
            println(io, "<text x=\"$x0\" y=\"$(y0 - 14)\" font-size=\"14\" font-weight=\"600\">$cores ядер</text>")
            if panel == 1
                println(io, "<text font-size=\"13\" text-anchor=\"middle\" transform=\"translate($(x0 - 50),$(y0 + ph / 2)) rotate(-90)\">ускорение S</text>")
            end
            println(io, "<text x=\"$(x0 + pw / 2)\" y=\"$(y0 + ph + 40)\" font-size=\"13\" text-anchor=\"middle\">ранги × потоки</text>")
            println(io, "<rect x=\"$x0\" y=\"$y0\" width=\"$pw\" height=\"$ph\" fill=\"#fbfbfb\" stroke=\"#d0d5dd\"/>")
            for tick in (0, 7, 14, 21, 28)
                y = y0 + ph - tick / ymax * ph
                println(io, "<line x1=\"$x0\" y1=\"$y\" x2=\"$(x0 + pw)\" y2=\"$y\" stroke=\"#e6e8ec\"/>")
                println(io, "<text x=\"$(x0 - 8)\" y=\"$(y + 4)\" font-size=\"12\" text-anchor=\"end\">$tick</text>")
            end
            slot = pw / length(schemes)
            bar = slot * 0.46
            for (index, (np, threads)) in enumerate(schemes)
                speedup = measured_speedup(rows, np, threads)
                cx = x0 + (index - 0.5) * slot
                top = y0 + ph - speedup / ymax * ph
                println(io, "<rect x=\"$(cx - bar / 2)\" y=\"$top\" width=\"$bar\" height=\"$(y0 + ph - top)\" fill=\"#2166ac\"/>")
                println(io, "<text x=\"$cx\" y=\"$(top + 16)\" font-size=\"12\" text-anchor=\"middle\" fill=\"white\">$(comma1(speedup))</text>")
                println(io, "<text x=\"$cx\" y=\"$(y0 + ph + 18)\" font-size=\"12\" text-anchor=\"middle\">$(np)×$threads</text>")
            end
        end
        println(io, "</g></svg>")
    end
end

function main()
    root = dirname(@__DIR__)
    csv = get(ARGS, 1, joinpath(root, "results", "bend-time-72432.csv"))
    out = get(ARGS, 2, joinpath(@__DIR__, "bend-time-speedup.svg"))
    rows = read_rows(csv)
    write_figure(rows, out)
    layouts = joinpath(@__DIR__, "bend-time-layouts.svg")
    write_layouts(rows, layouts)
    println(out)
    println(layouts)
end

main()
