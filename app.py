"""Interactive dashboard. Launch with python -m streamlit run app.py."""

from time import perf_counter

import streamlit as st

from linkedin_walker.simulation import Settings, simulate
from linkedin_walker.visualizer import render_charts


@st.cache_data(show_spinner=False, max_entries=8)
def dashboard(settings: Settings):
    """Cache scores and the matching PNGs together, including on repeated runs."""
    result = simulate(settings)
    return (
        result.graph.number_of_edges(),
        len(result.hidden),
        result.gibbs_accuracy,
        result.propagation_accuracy,
        render_charts(result),
    )


def controls() -> Settings:
    defaults = Settings()
    st.sidebar.header("Simulation settings")
    nodes = st.sidebar.slider("People", 100, 500, defaults.num_nodes, 50)
    known = st.sidebar.slider(
        "Known job titles", 5, 80, int(defaults.known_fraction * 100), 5, format="%d%%"
    )
    within = st.sidebar.slider(
        "Connection probability within a profession", 0.10, 0.80, defaults.p_in, 0.05
    )
    between = st.sidebar.slider(
        "Connection probability across professions", 0.01, 0.10, defaults.p_out, 0.01
    )
    iterations = st.sidebar.slider("Gibbs iterations", 50, 300, defaults.iterations, 50)
    burn_in = min(defaults.burn_in, iterations // 2)
    st.sidebar.caption(
        f"Discard the first {burn_in} iterations, then tally the remaining {iterations - burn_in} samples."
    )
    return Settings(
        num_nodes=nodes,
        known_fraction=known / 100,
        p_in=within,
        p_out=between,
        iterations=iterations,
        burn_in=burn_in,
        walk_length=20,
        num_walks=10,
    )


def main():
    st.set_page_config(
        page_title="LinkedIn Random Walker",
        page_icon="🔗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("LinkedIn Random Walker")
    st.write("How accurately can we infer a person’s profession from their connections?")
    settings = controls()
    if not st.sidebar.button("Run Simulation", type="primary"):
        st.info("Choose the network settings in the sidebar and select **Run Simulation**.")
        st.subheader("How the experiment works")
        st.markdown("""
        We generate a synthetic network with five professional communities. People
        in the same profession are usually more likely to connect. This tendency
        is called **homophily**.

        We reveal a sample of job titles in each community. **Gibbs sampling**
        combines nearby labels with evidence from random walks. **Label propagation**
        spreads the revealed labels through the graph. Both methods are scored
        on the same hidden people.
        """)
        st.caption(
            "Try moving the two connection probabilities closer together to weaken the community structure."
        )
        return

    start = perf_counter()
    with st.spinner("Simulating the network and drawing charts…"):
        edges, hidden, gibbs, propagation, charts = dashboard(settings)
    st.success(f"Simulation completed in {perf_counter() - start:.1f} seconds!")
    st.subheader("Prediction accuracy")
    a, b, c, d = st.columns(4)
    a.metric("People", settings.num_nodes)
    b.metric("Connections", edges)
    c.metric("Gibbs sampling", f"{gibbs:.1%}")
    d.metric("Label propagation", f"{propagation:.1%}")
    st.caption(
        f"Scored on {hidden} hidden job titles. The dashboard uses 10 walks of length 20 per person."
    )
    st.subheader("Actual and predicted professions")
    left, right = st.columns(2)
    left.image(charts["graph_true"], caption="True labels")
    right.image(charts["graph_gibbs"], caption="Gibbs predictions with revealed labels retained")
    st.subheader("Classification errors and connections")
    left, right = st.columns(2)
    left.image(charts["confusion_matrix"], caption="Correct predictions lie on the diagonal.")
    right.image(charts["degree_distribution"], caption="Number of connections per person")
    st.subheader("Sampling diagnostics")
    st.write(
        "The accuracy curve tracks individual draws. The score above uses each person’s most frequent label after burn-in."
    )
    st.image(charts["diagnostics"])


if __name__ == "__main__":
    main()
