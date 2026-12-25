"""Reusable Plotly network visualization builders for fraud ring subgraphs."""

from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go

from graphguard.schemas import EntityType, RingExplanation

_ENTITY_COLORS: dict[EntityType, str] = {
    EntityType.ACCOUNT: "#2563eb",
    EntityType.DEVICE: "#f59e0b",
    EntityType.MERCHANT: "#10b981",
}


def build_plotly_subgraph_figure(explanation: RingExplanation) -> go.Figure:
    """Render an interactive Plotly ego-subgraph highlighting high-importance ring edges."""
    g = nx.Graph()
    node_lookup = {n.node_id: n for n in explanation.subgraph_nodes}
    for node in explanation.subgraph_nodes:
        g.add_node(node.node_id)
    for edge in explanation.suspicious_edges:
        g.add_edge(edge.source, edge.target, importance=edge.importance, edge_type=edge.edge_type)

    if g.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(title="No active subgraph nodes to display", height=360)
        return fig

    pos = nx.spring_layout(g, seed=42, k=0.8)

    traces: list[go.Scatter] = []
    for edge in explanation.suspicious_edges:
        if edge.source not in pos or edge.target not in pos:
            continue
        x0, y0 = pos[edge.source]
        x1, y1 = pos[edge.target]
        is_high = edge.importance >= 0.5
        traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line={
                    "width": 1.5 + 3.5 * edge.importance,
                    "color": "#ef4444" if is_high else "#94a3b8",
                },
                hoverinfo="text",
                text=f"{edge.source} -[{edge.edge_type.value}]-> {edge.target} "
                f"(imp={edge.importance:.2f}, w={edge.weight:.0f})",
                showlegend=False,
            )
        )

    for etype, color in _ENTITY_COLORS.items():
        subset = [n for n in explanation.subgraph_nodes if n.entity_type == etype]
        if not subset:
            continue
        xs = [pos[n.node_id][0] for n in subset]
        ys = [pos[n.node_id][1] for n in subset]
        sizes = [24 if n.is_target else 15 for n in subset]
        borders = ["#111827" if n.is_target else "#ffffff" for n in subset]
        labels = [n.node_id.split(":", 1)[-1] for n in subset]
        hovers = [
            f"{n.node_id}<br>type={n.entity_type.value}<br>deg={n.degree}"
            f"<br>tx_window={n.recent_tx_count}<br>target={n.is_target}"
            for n in subset
        ]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=labels,
                textposition="top center",
                hovertext=hovers,
                hoverinfo="text",
                name=etype.value.capitalize(),
                marker={
                    "size": sizes,
                    "color": color,
                    "line": {"width": 2, "color": borders},
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Transaction Ego-Subgraph & Salient Ring Links",
        showlegend=True,
        hovermode="closest",
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=440,
    )
    _ = node_lookup
    return fig
