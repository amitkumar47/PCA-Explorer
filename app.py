import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- Page Config ---
st.set_page_config(layout="wide", page_title="NumPy PCA Explorer")

st.title("PCA Explorer")
st.markdown("""
This tool uses **pure Linear Algebra** (NumPy) to perform PCA.
1. **Click gray points** to create your dataset.
2. Follow the buttons in the Sidebar to compute the math step-by-step.
""")

# --- State Management ---
if 'data_points' not in st.session_state:
    st.session_state.data_points = [] 
if 'eigenvectors' not in st.session_state:
    st.session_state.eigenvectors = None
if 'eigenvalues' not in st.session_state:
    st.session_state.eigenvalues = None
if 'mean_vec' not in st.session_state:
    st.session_state.mean_vec = None
if 'show_vectors' not in st.session_state:
    st.session_state.show_vectors = False

# --- Helper: Ghost Grid for Clicking ---
@st.cache_data
def get_ghost_grid(range_val=20):
    x_vals = np.arange(-range_val, range_val + 1, 1)
    y_vals = np.arange(-range_val, range_val + 1, 1)
    X, Y = np.meshgrid(x_vals, y_vals)
    return pd.DataFrame({'x': X.flatten(), 'y': Y.flatten()})

ghost_df = get_ghost_grid()

# --- Sidebar: The Math Logic ---
with st.sidebar:
    st.header("Step-by-Step Math")

    # RESET
    if st.button("0. Reset Data"):
        st.session_state.data_points = []
        st.session_state.eigenvectors = None
        st.session_state.show_vectors = False
        st.rerun()

    st.divider()

    # STEP 1: COVARIANCE
    if st.button("1. Calculate Covariance"):
        if len(st.session_state.data_points) > 1:
            X = np.array(st.session_state.data_points)
            
            # 1. Calculate Mean
            mean_vec = np.mean(X, axis=0)
            st.session_state.mean_vec = mean_vec
            
            cov_matrix = np.cov(X.T)
            
            st.write("Computed Covariance Matrix:")
            
            # --- THE FIX IS HERE ---
            # We format the numbers into a string manually instead of using st.write inside st.latex
            latex_matrix = r"\begin{bmatrix} " + \
                           f"{cov_matrix[0,0]:.2f} & {cov_matrix[0,1]:.2f} \\\\ " + \
                           f"{cov_matrix[1,0]:.2f} & {cov_matrix[1,1]:.2f} " + \
                           r"\end{bmatrix}"
            
            st.latex(r"\Sigma = " + latex_matrix)
            # -----------------------
            
        else:
            st.error("Please add at least 2 points.")

    # STEP 2: EIGEN DECOMPOSITION
    if st.button("2. Calculate Eigen Vectors"):
        if len(st.session_state.data_points) > 1:
            X = np.array(st.session_state.data_points)
            mean_vec = np.mean(X, axis=0)
            X_centered = X - mean_vec
            cov_matrix = np.cov(X_centered.T)
            
            # 1. Eigen Decomposition
            vals, vecs = np.linalg.eig(cov_matrix)
            
            # 2. Sort them (Highest eigenvalue = PC1)
            idx = vals.argsort()[::-1]
            sorted_vals = vals[idx]
            sorted_vecs = vecs[:, idx]
            
            st.session_state.eigenvalues = sorted_vals
            st.session_state.eigenvectors = sorted_vecs
            st.session_state.mean_vec = mean_vec
            
            st.success("Eigenvectors Calculated!")
            
            # Display values nicely
            st.write("**PC1 (High Variance):**")
            st.write(f"Value: {sorted_vals[0]:.2f}")
            st.code(f"{sorted_vecs[:, 0]}")
            
            st.write("**PC2 (Low Variance):**")
            st.write(f"Value: {sorted_vals[1]:.2f}")
            st.code(f"{sorted_vecs[:, 1]}")
        else:
            st.error("Need more data.")

    # STEP 3: VISUALIZE
    if st.button("3. Visualize on Plot"):
        if st.session_state.eigenvectors is not None:
            st.session_state.show_vectors = True
        else:
            st.warning("Run Step 2 first.")

# --- Main Area ---
col_graph, col_info = st.columns([2, 1])

with col_graph:
    st.subheader("Interactive Graph")
    
    fig = go.Figure()

    # Grid Points
    existing_set = set(tuple(p) for p in st.session_state.data_points)
    available_ghosts = ghost_df[~ghost_df.apply(lambda row: (row['x'], row['y']) in existing_set, axis=1)]

    fig.add_trace(go.Scatter(
        x=available_ghosts['x'], y=available_ghosts['y'],
        mode='markers',
        marker=dict(color='lightgray', size=6, opacity=0.3),
        hoverinfo='none',
        name='Grid'
    ))

    # Selected Points
    if st.session_state.data_points:
        data_arr = np.array(st.session_state.data_points)
        fig.add_trace(go.Scatter(
            x=data_arr[:, 0], y=data_arr[:, 1],
            mode='markers',
            marker=dict(color='red', size=12, line=dict(width=1, color='black')),
            name='Your Data'
        ))

    # Eigenvectors
    if st.session_state.show_vectors and st.session_state.eigenvectors is not None:
        mean_x, mean_y = st.session_state.mean_vec
        vecs = st.session_state.eigenvectors
        scale = 6
        
        # PC1
        fig.add_trace(go.Scatter(
            x=[mean_x, mean_x + vecs[0, 0] * scale],
            y=[mean_y, mean_y + vecs[1, 0] * scale],
            mode='lines+markers',
            line=dict(color='blue', width=4),
            name='PC1'
        ))
        
        # PC2
        fig.add_trace(go.Scatter(
            x=[mean_x, mean_x + vecs[0, 1] * scale],
            y=[mean_y, mean_y + vecs[1, 1] * scale],
            mode='lines+markers',
            line=dict(color='green', width=4),
            name='PC2'
        ))

    # fig.update_layout(
    #     xaxis=dict(range=[-11, 11], zeroline=True, title="X"),
    #     yaxis=dict(range=[-11, 11], zeroline=True, title="Y"),
    #     height=600,
    #     clickmode='event+select',
    #     dragmode='select',
    #     showlegend=True
    # )
#     fig.update_layout(
#     xaxis=dict(range=[-11, 11], zeroline=True, title="X"),
#     yaxis=dict(
#         range=[-11, 11],
#         zeroline=True,
#         title="Y",
#         scaleanchor="x"       # <-- equal scaling added here
#     ),
#     height=600,
#     clickmode='event+select',
#     dragmode='select',
#     showlegend=True
# )
    fig.update_layout(
            xaxis=dict(range=[-11, 11], zeroline=True, title="X"),
            yaxis=dict(
                range=[-11, 11],
                zeroline=True,
                title="Y",
                scaleanchor="x"
            ),
            height=600,
            clickmode='event+select',
            showlegend=True,
            # Plotly defaults to 'zoom' or 'pan' dragmode.
            # Streamlit's on_select forces the selection tool when interacting.
        )
        # NOTE: To select a single point in Plotly's selection mode, you must click
        # the point and then click outside the selection box, or double-click quickly.

    selection = st.plotly_chart(fig, on_select="rerun", use_container_width=True)

    if selection and selection["selection"]["points"]:
        new_indices = [p["point_index"] for p in selection["selection"]["points"] if p["curve_number"] == 0]
        if new_indices:
            new_coords = available_ghosts.iloc[new_indices][['x', 'y']].values.tolist()
            for pt in new_coords:
                if tuple(pt) not in existing_set:
                    st.session_state.data_points.append(pt)
            st.rerun()

with col_info:
    st.subheader("Step 4: Projection (1D)")
    
    if st.button("Project to 1D"):
        if st.session_state.eigenvectors is not None:
            # PURE NUMPY TRANSFORMATION
            X = np.array(st.session_state.data_points)
            X_centered = X - st.session_state.mean_vec
            PC1_vector = st.session_state.eigenvectors[:, 0]
            
            # Dot Product
            projection_1d = np.dot(X_centered, PC1_vector)
            
            fig_1d = go.Figure()
            fig_1d.add_trace(go.Scatter(
                x=projection_1d,
                y=np.zeros_like(projection_1d),
                mode='markers',
                marker=dict(color='blue', size=10, opacity=0.8),
                name='1D Points'
            ))
            
            fig_1d.update_layout(
                title="Data flattened onto PC1",
                yaxis=dict(showticklabels=False, showgrid=False, zeroline=True),
                xaxis=dict(title="Position along PC1"),
                height=250
            )
            st.plotly_chart(fig_1d, use_container_width=True)
        else:
            st.warning("Calculate Eigen Vectors first!")
    
    if st.session_state.data_points:
        st.divider()
        st.dataframe(pd.DataFrame(st.session_state.data_points, columns=["x", "y"]), height=200)