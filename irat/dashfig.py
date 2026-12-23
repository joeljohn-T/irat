import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import dash as D


def base_layout(fig, height=420, title=None):
    fig.update_layout(
        height=height,
        title=dict(text=title, font=dict(family=D.FONT_DISPLAY, size=16, color=D.INK), x=0, xanchor="left") if title else None,
        font=dict(family=D.FONT_BODY, size=13, color=D.INK),
        paper_bgcolor=D.PANEL,
        plot_bgcolor=D.PANEL,
        margin=dict(l=16, r=16, t=48 if title else 16, b=16),
        legend=dict(font=dict(family=D.FONT_BODY, size=12), bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


def style_axes(fig):
    fig.update_xaxes(showgrid=True, gridcolor=D.LINE, zeroline=False, linecolor=D.LINE, tickfont=dict(family=D.FONT_MONO, size=11, color=D.GREY))
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=D.LINE, tickfont=dict(family=D.FONT_MONO, size=11, color=D.GREY))
    return fig


def wrapped(labels, width=16):
    return ["<br>".join(textwrap.wrap(str(v), width)) or str(v) for v in labels]


def line_layers(geojson, colour, width, opacity=1.0):
    return dict(sourcetype="geojson", source=geojson, type="line", color=colour, line=dict(width=width), opacity=opacity)


def map_layout(fig, view, layers=None, height=560):
    fig.update_layout(
        map=dict(style="white-bg", center=dict(lon=view["lon"], lat=view["lat"]), zoom=view["zoom"], layers=layers or []),
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=D.PANEL,
        font=dict(family=D.FONT_BODY, size=12, color=D.INK),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.9)", bordercolor=D.LINE, borderwidth=1, font=dict(family=D.FONT_BODY, size=12)),
    )
    return fig


def cell_map(cells, values, view, title, vmin=0.0, vmax=1.0, scale=None, layers=None, hover=None, size=7, height=560, colorbar=None):
    fig = go.Figure()
    text = hover if hover is not None else [f"{c}<br>{title}: {v:.3f}" for c, v in zip(cells["cell"], values)]
    fig.add_trace(go.Scattermap(
        lon=cells["lon"], lat=cells["lat"], mode="markers",
        marker=dict(size=size, color=np.asarray(values, float), colorscale=scale or D.sequential_scale(), cmin=vmin, cmax=vmax, opacity=0.9,
                    colorbar=dict(title=dict(text=colorbar or title, font=dict(family=D.FONT_BODY, size=12)), thickness=12, len=0.6, x=0.99, xanchor="right",
                                  tickfont=dict(family=D.FONT_MONO, size=11))),
        text=text, hoverinfo="text", name=title, showlegend=False))
    return map_layout(fig, view, layers, height)


def flag_map(cells, state, view, layers=None, size=7, height=560, legend=True):
    classes = [
        ("Flagged and a pothole is there", state["hit"], D.ACCENT),
        ("False alarm", state["false_alarm"], D.AMBER),
        ("Pothole not flagged", state["missed"], D.INK),
    ]
    fig = go.Figure()
    quiet = ~(state["hit"] | state["false_alarm"] | state["missed"])
    fig.add_trace(go.Scattermap(lon=cells["lon"][quiet], lat=cells["lat"][quiet], mode="markers", marker=dict(size=max(size - 3, 3), color="#D6D3D1", opacity=0.7),
                                text=cells["cell"][quiet], hoverinfo="text", name="Nothing flagged, no pothole"))
    for name, mask, colour in classes:
        fig.add_trace(go.Scattermap(lon=cells["lon"][mask], lat=cells["lat"][mask], mode="markers", marker=dict(size=size, color=colour, opacity=0.95),
                                    text=cells["cell"][mask], hoverinfo="text", name=name))
    return map_layout(fig, view, layers, height).update_layout(showlegend=legend)


def before_after(days, rows, spans, height=260):
    fig = go.Figure()
    t = days["from_repair"].to_numpy()
    for column, name, colour in rows:
        found = spans(days[column].to_numpy() > 0)
        fig.add_trace(go.Bar(y=[name] * max(len(found), 1), base=[int(t[a]) for a, _ in found] or [int(t[0])], x=[b - a for a, b in found] or [0], orientation="h", marker_color=colour, width=0.55, showlegend=False,
                             hovertemplate=name + ": %{x} days from day %{base}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=D.INK, width=2, dash="dot"), annotation=dict(text="repaired", font=dict(family=D.FONT_BODY, size=12, color=D.INK), yanchor="bottom"))
    fig.update_layout(barmode="overlay")
    base_layout(fig, height)
    fig.update_layout(margin=dict(t=36, b=44))
    style_axes(fig)
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=D.FONT_BODY, size=13, color=D.INK))
    fig.update_xaxes(range=[int(t[0]), int(t[-1]) + 1], title=dict(text="days from the repair", font=dict(size=12)))
    return fig


def ward_map(geojson, wards, value, view, title, vmin=None, vmax=None, scale=None, height=520, hover=None, colorbar=None, showscale=None):
    vals = np.asarray(wards[value], float)
    lo = np.nanmin(vals) if vmin is None else vmin
    hi = np.nanmax(vals) if vmax is None else vmax
    fig = go.Figure(go.Choroplethmap(
        geojson=geojson, locations=wards["ward_no"], featureidkey="properties.ward_no", z=vals, zmin=lo, zmax=hi,
        colorscale=scale or D.sequential_scale(), marker=dict(line=dict(width=0.4, color="#FFFFFF"), opacity=0.92),
        text=hover if hover is not None else wards["ward_no"].astype(str), hoverinfo="text", showscale=showscale,
        colorbar=dict(title=dict(text=colorbar or title, font=dict(family=D.FONT_BODY, size=12)), thickness=12, len=0.6, x=0.99, xanchor="right",
                      tickfont=dict(family=D.FONT_MONO, size=11))))
    return map_layout(fig, view, None, height)


def point_map(lons, lats, values, view, title, scale=None, vmin=None, vmax=None, hover=None, size=10, height=520, layers=None):
    fig = go.Figure(go.Scattermap(
        lon=lons, lat=lats, mode="markers",
        marker=dict(size=size, color=np.asarray(values, float), colorscale=scale or D.sequential_scale(), cmin=vmin, cmax=vmax, opacity=0.95,
                    colorbar=dict(title=dict(text=title, font=dict(family=D.FONT_BODY, size=12)), thickness=12, len=0.6, x=0.99, xanchor="right",
                                  tickfont=dict(family=D.FONT_MONO, size=11))),
        text=hover, hoverinfo="text", showlegend=False))
    return map_layout(fig, view, layers, height)


def forest(rows, label, est, lo, hi, title=None, height=None, colour_by=None):
    n = len(rows)
    fig = go.Figure()
    for i, r in rows.reset_index(drop=True).iterrows():
        colour = D.ACCENT if r[est] >= 0 else D.AMBER
        if colour_by is not None:
            colour = colour_by(r)
        fig.add_trace(go.Scatter(
            x=[r[est]], y=[r[label]], mode="markers",
            error_x=dict(type="data", symmetric=False, array=[r[hi] - r[est]], arrayminus=[r[est] - r[lo]], color=colour, thickness=2, width=6),
            marker=dict(size=10, color=colour), hovertemplate=f"{r[label]}<br>{r[est]:.3f} ({r[lo]:.3f} to {r[hi]:.3f})<extra></extra>", showlegend=False))
    fig.add_vline(x=0, line=dict(color=D.GREY, width=1, dash="dot"))
    fig.update_yaxes(autorange="reversed")
    base_layout(fig, height or max(180, 56 * n + 80), title)
    return style_axes(fig)


def bars(frame, x, y, title=None, height=360, colour=None, horizontal=False, error_lo=None, error_hi=None, text=None, percent=False):
    fig = go.Figure()
    kwargs = dict(marker_color=colour or D.ACCENT)
    if error_lo is not None and error_hi is not None:
        arr = (frame[error_hi] - frame[y]).to_numpy(float)
        arrm = (frame[y] - frame[error_lo]).to_numpy(float)
        kwargs["error_y" if not horizontal else "error_x"] = dict(type="data", symmetric=False, array=arr, arrayminus=arrm, color=D.INK, thickness=1.5, width=4)
    if horizontal:
        fig.add_trace(go.Bar(y=frame[x], x=frame[y], orientation="h", text=text, textposition="outside" if text is not None else None, **kwargs))
        fig.update_yaxes(autorange="reversed")
    else:
        fig.update_xaxes(tickangle=0)
        fig.add_trace(go.Bar(x=wrapped(frame[x]), y=frame[y], text=text, textposition="outside" if text is not None else None, **kwargs))
    if percent:
        fig.update_yaxes(tickformat=".0%")
    base_layout(fig, height, title)
    return style_axes(fig)


def grouped_bars(frame, x, ys, names, colours, title=None, height=360, percent=False):
    fig = go.Figure()
    for y, n, c in zip(ys, names, colours):
        fig.add_trace(go.Bar(x=wrapped(frame[x]), y=frame[y], name=n, marker_color=c))
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=0)
    base_layout(fig, height, title)
    if percent:
        fig.update_traces(texttemplate="%{y:.0%}", textposition="outside", cliponaxis=False)
        fig.update_yaxes(tickformat=".0%")
    return style_axes(fig)


def stacked_bars(frame, x, ys, names, colours, title=None, height=320):
    fig = go.Figure()
    for y, n, c in zip(ys, names, colours):
        fig.add_trace(go.Bar(x=frame[x], y=frame[y], name=n, marker_color=c))
    fig.update_layout(barmode="stack")
    base_layout(fig, height, title)
    return style_axes(fig)


def lines(frame, x, ys, names, colours, title=None, height=320, dashes=None):
    fig = go.Figure()
    for i, (y, n, c) in enumerate(zip(ys, names, colours)):
        fig.add_trace(go.Scatter(x=frame[x], y=frame[y], mode="lines", name=n, line=dict(color=c, width=2, dash=(dashes[i] if dashes else "solid"))))
    base_layout(fig, height, title)
    return style_axes(fig)


def geojson_layers(wards_geojson=None, roads_geojson=None):
    layers = []
    if wards_geojson is not None:
        layers.append(line_layers(wards_geojson, "#A8A29E", 0.8, 0.9))
    if roads_geojson is not None:
        layers.append(line_layers(roads_geojson, "#D6D3D1", 0.8, 0.9))
    return layers


def geojson_points(fc):
    pts = []

    def walk(c):
        if isinstance(c, (list, tuple)) and len(c) and isinstance(c[0], (int, float)):
            pts.append(c[:2])
        else:
            for x in c:
                walk(x)

    for f in fc["features"]:
        walk(f["geometry"]["coordinates"])
    return np.array(pts, float)


def demo_map(cells, posterior, flagged, tracks, view, title="Belief", height=540, layers=None):
    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lon=cells["lon"], lat=cells["lat"], mode="markers",
        marker=dict(size=16, color=np.asarray(posterior, float), colorscale=D.sequential_scale(), cmin=0.0, cmax=1.0, opacity=0.85,
                    colorbar=dict(title=dict(text=title, font=dict(family=D.FONT_BODY, size=12)), thickness=12, len=0.6, x=0.99, xanchor="right",
                                  tickfont=dict(family=D.FONT_MONO, size=11))),
        text=[f"{c}<br>belief {p:.3f}" for c, p in zip(cells["cell"], posterior)], hoverinfo="text", name="Cell", showlegend=False))
    flagged = np.asarray(flagged, bool)
    if flagged.any():
        fig.add_trace(go.Scattermap(lon=cells["lon"][flagged], lat=cells["lat"][flagged], mode="markers",
                                    marker=dict(size=26, color=D.INK, opacity=0.18), hoverinfo="skip", name="Flagged cell"))
    if len(tracks):
        fig.add_trace(go.Scattermap(lon=tracks["lon"], lat=tracks["lat"], mode="markers", marker=dict(size=6, color=D.AMBER, opacity=0.9),
                                    text=[f"drive {d}, track {t}<br>{s}" for d, t, s in zip(tracks["drive"], tracks["track"], tracks["surface"])],
                                    hoverinfo="text", name="Marked"))
    return map_layout(fig, view, layers, height)


def route_map(cells, belief, flagged, tracks, route, view, title="Belief", height=540):
    fig = demo_map(cells, belief, flagged, tracks, view, title=title, height=height)
    for drive, r in route.groupby("drive", sort=True):
        fig.add_trace(go.Scattermap(lon=r["lon"], lat=r["lat"], mode="lines", line=dict(color=D.GREY, width=2), hoverinfo="skip", name=f"Road {drive}", showlegend=False))
    lines = [t for t in fig.data if t.mode == "lines"]
    fig.data = tuple(lines) + tuple(t for t in fig.data if t.mode != "lines")
    return fig


def replay_map(cells, posterior, flagged, tracks, view, position=None, title="Belief now", height=470):
    placed = tracks[tracks["in_span"]] if len(tracks) else tracks
    fig = demo_map(cells, posterior, flagged, placed, view, title=title, height=height)
    if position is not None and position[2]:
        fig.add_trace(go.Scattermap(lon=[position[1]], lat=[position[0]], mode="markers", marker=dict(size=13, color=D.INK), hoverinfo="skip", name="Vehicle"))
    return fig
