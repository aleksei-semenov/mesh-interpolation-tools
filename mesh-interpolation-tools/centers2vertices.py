import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial import Delaunay

def generate_mesh(n_vertices=20):
    """Generate a random triangular mesh with approximately n_vertices"""
    points = np.random.rand(n_vertices, 2)
    tri = Delaunay(points)
    vertices = points
    triangles = tri.simplices
    return vertices, triangles

def compute_centroids(vertices, triangles):
    """Compute centroids of triangles"""
    centroids = []
    for tri in triangles:
        A, B, C = vertices[tri]
        centroids.append((A + B + C) / 3.0)
    return np.array(centroids)

# def compute_dual_areas(vertices, triangles):
#     """Compute dual areas for vertices (barycentric areas)"""
#     n_verts = len(vertices)
#     A_v = np.zeros(n_verts)
#     for tri in triangles:
#         A, B, C = vertices[tri]
#         area = 0.5 * np.abs((B[0]-A[0])*(C[1]-A[1]) - (C[0]-A[0])*(B[1]-A[1]))
#         A_v[tri] += area / 3.0
#     return A_v

# def compute_Vt(triangle_verts, vertex_pos):
#     """
#     Compute V_t for a specific vertex in a CCW-ordered triangle
#     triangle_verts: [v0, v1, v2] (counter-clockwise order)
#     vertex_pos: Index of the vertex (0, 1, or 2) in the triangle
#     """
#     a, b = triangle_verts[(vertex_pos + 1) % 3], triangle_verts[(vertex_pos - 1) % 3]
#     edge = b - a
#     return 0.5 * np.array([edge[1], -edge[0]])

# def precompute_geometry(vertices, triangles):
#     """Precompute geometric quantities for efficient calculations"""
#     n_verts = len(vertices)
#     A_v = compute_dual_areas(vertices, triangles)
    
#     # Vertex-to-triangle adjacency with Vt
#     v_to_tris = [[] for _ in range(n_verts)]
#     for tri_idx, tri in enumerate(triangles):
#         tri_verts = vertices[tri]
#         for local_idx, v in enumerate(tri):
#             V_t = compute_Vt(tri_verts, local_idx)
#             v_to_tris[v].append((tri_idx, V_t))
            
#     return A_v, v_to_tris

import numpy as np
from collections import defaultdict

def compute_dual_cell_geometry(vertices, triangles):
    """Precompute geometry for divergence/curl calculations:
    - centroids: triangle centroids
    - A_v: dual cell areas (vertex areas)
    - edge_geometry: for each edge, store (midpoint, normals, tangents, lengths)
    - vertex_edges: for each vertex, store connected edges
    """
    n_vertices = len(vertices)
    n_triangles = len(triangles)
    
    # Compute triangle centroids and areas
    centroids = np.mean(vertices[triangles], axis=1)
    print("Centroids at compute dual cell geometry", centroids)
    tri_areas = 0.5 * np.abs(
        np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                 vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    )
    
    # Compute dual cell areas (vertex areas)
    A_v = np.zeros(n_vertices)
    for i, tri in enumerate(triangles):
        A_v[tri] += tri_areas[i] / 3
    
    # Precompute edge geometry
    edge_geometry = defaultdict(list)
    vertex_edges = defaultdict(list)
    
    for tri_idx, tri in enumerate(triangles):
        c = centroids[tri_idx]
        for i in range(3):
            v1, v2 = tri[i], tri[(i+1)%3]
            edge_key = tuple(sorted((v1, v2)))
            
            # Only process each edge once per triangle
            if edge_key not in vertex_edges[v1]:
                vertex_edges[v1].append(edge_key)
            if edge_key not in vertex_edges[v2]:
                vertex_edges[v2].append(edge_key)
            
            # Compute edge midpoint
            midpoint = (vertices[v1] + vertices[v2]) / 2.0
            
            # Segment from midpoint to centroid
            seg_vec = c - midpoint
            length = np.linalg.norm(seg_vec)
            
            if length > 1e-12:
                tangent = seg_vec / length
                normal = np.array([tangent[1], -tangent[0]])  # Rotated 90° CCW
            else:
                tangent = np.zeros(2)
                normal = np.zeros(2)
            
            # Store geometry for this triangle's contribution to the edge
            edge_geometry[edge_key].append({
                'triangle': tri_idx,
                'midpoint': midpoint,
                'normal': normal,
                'tangent': tangent,
                'length': length
            })
    
    return centroids, A_v, edge_geometry, vertex_edges

def centroid_based_divergence(vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges):
    """Compute divergence using centroid velocities and edge-based formula:
    (div u)_v = (1/A_v) * Σ [u1·n1*l1 + u2·n2*l2] for all edges incident to v
    """
    n_vertices = len(vertices)
    div = np.zeros(n_vertices)
    
    for v in range(n_vertices):
        total_flux = 0.0
        for edge_key in vertex_edges[v]:
            # Get both segments from the edge (usually 2 for internal edges)
            for seg in edge_geometry[edge_key]:
                tri_idx = seg['triangle']
                total_flux += np.dot(u_centroids[tri_idx], seg['normal']) * seg['length']
        
        div[v] = total_flux / A_v[v] if A_v[v] > 1e-12 else 0.0
    
    return div

def centroid_based_curl(vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges):
    """Compute curl using centroid velocities and edge-based formula:
    (curl u)_v = (1/A_v) * Σ [u1·τ1*l1 + u2·τ2*l2] for all edges incident to v
    """
    n_vertices = len(vertices)
    curl = np.zeros(n_vertices)
    
    for v in range(n_vertices):
        total_circulation = 0.0
        for edge_key in vertex_edges[v]:
            for seg in edge_geometry[edge_key]:
                tri_idx = seg['triangle']
                total_circulation += np.dot(u_centroids[tri_idx], seg['tangent']) * seg['length']
        
        curl[v] = total_circulation / A_v[v] if A_v[v] > 1e-12 else 0.0
    
    return curl

def vertex_based_divergence(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges):
    """Compute divergence using vertex velocities and edge-based formula:
    (div u)_v = (1/A_v) * Σ [(u1+u2)/2 · (n1*l1 + n2*l2)/2] for all edges incident to v
    """
    n_vertices = len(vertices)
    div = np.zeros(n_vertices)
    
    for v in range(n_vertices):
        total_flux = 0.0
        for edge_key in vertex_edges[v]:
            # Identify the other vertex on this edge
            v1, v2 = edge_key
            other_vertex = v2 if v == v1 else v1
            
            # Compute (n1*l1 + n2*l2) for the edge
            normal_sum = np.zeros(2)
            for seg in edge_geometry[edge_key]:
                normal_sum += seg['normal'] * seg['length']
            
            # Compute (u1 + u2)/2
            u_avg = (u_vertices[v] + u_vertices[other_vertex]) / 2.0
            
            # Add edge contribution: (u_avg) · (normal_sum)/2
            total_flux += np.dot(u_avg, normal_sum) / 2.0
        
        div[v] = total_flux / A_v[v] if A_v[v] > 1e-12 else 0.0
    
    return div

def vertex_based_curl(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges):
    """Compute curl using vertex velocities and edge-based formula:
    (curl u)_v = (1/A_v) * Σ [(u1+u2)/2 · (τ1*l1 + τ2*l2)/2] for all edges incident to v
    """
    n_vertices = len(vertices)
    curl = np.zeros(n_vertices)
    
    for v in range(n_vertices):
        total_circulation = 0.0
        for edge_key in vertex_edges[v]:
            # Identify the other vertex on this edge
            v1, v2 = edge_key
            other_vertex = v2 if v == v1 else v1
            
            # Compute (τ1*l1 + τ2*l2) for the edge
            tangent_sum = np.zeros(2)
            for seg in edge_geometry[edge_key]:
                tangent_sum += seg['tangent'] * seg['length']
            
            # Compute (u1 + u2)/2
            u_avg = (u_vertices[v] + u_vertices[other_vertex]) / 2.0
            
            # Add edge contribution: (u_avg) · (tangent_sum)/2
            total_circulation += np.dot(u_avg, tangent_sum) / 2.0
        
        curl[v] = total_circulation / A_v[v] if A_v[v] > 1e-12 else 0.0
    
    return curl

def initial_interpolation(vertices, triangles, u_centroids):
    """Simple linear interpolation from centroids to vertices"""
    n_verts = len(vertices)
    u_vertices = np.zeros((n_verts, 2))
    counts = np.zeros(n_verts)
    
    for tri_idx, tri in enumerate(triangles):
        for v in tri:
            u_vertices[v] += u_centroids[tri_idx]
            counts[v] += 1
            
    # Average the contributions
    for v in range(n_verts):
        if counts[v] > 0:
            u_vertices[v] /= counts[v]
            
    return u_vertices

def cost_function(u_flat, vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges, 
                  div_centroid, curl_centroid, u_initial, w_data=1.0, w_div=10.0, w_curl=10.0):
    """Cost function for optimization"""
    n_verts = len(vertices)
    u_vertices = u_flat.reshape((n_verts, 2))
    
    # 1. Data term: ||u_v^R - u_v||^2
    data_term = w_data * np.sum((u_vertices - u_initial)**2)
    
    # 2. Divergence term: ||(div)_v - div u_v||^2
    div_vertex = vertex_based_divergence(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges)
    div_term = w_div * np.sum((div_centroid - div_vertex)**2)
    
    # 3. Curl term: ||(curl)_v - curl u_v||^2
    curl_vertex = vertex_based_curl(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges)
    curl_term = w_curl * np.sum((curl_centroid - curl_vertex)**2)
    
    return data_term + div_term + curl_term

def calculate_errors(vertices, triangles, u_vertices, div_centroid, curl_centroid, A_v, edge_geometry, vertex_edges):
    """Calculate error statistics before/after optimization"""
    div_vertex = vertex_based_divergence(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges)
    curl_vertex = vertex_based_curl(vertices, triangles, u_vertices, A_v, edge_geometry, vertex_edges)
    
    div_error = np.mean(np.abs(div_centroid - div_vertex))
    curl_error = np.mean(np.abs(curl_centroid - curl_vertex))
    
    return {
        'div_mean_error': div_error,
        'curl_mean_error': curl_error,
        'div_max_error': np.max(np.abs(div_centroid - div_vertex)),
        'curl_max_error': np.max(np.abs(curl_centroid - curl_vertex)),
        'div_rmse': np.sqrt(np.mean((div_centroid - div_vertex)**2)),
        'curl_rmse': np.sqrt(np.mean((curl_centroid - curl_vertex)**2))
    }

def main():
    # Step 1: Generate mesh
    vertices, triangles = generate_mesh(20)
    centroids = compute_centroids(vertices, triangles)
    
    # Step 2: Create test vector field at centroids (u = (x, y) - div=2, curl=0)
    u_centroids = centroids.copy()
    
    # Step 3: Precompute geometry
    centroids, A_v, edge_geometry, vertex_edges = compute_dual_cell_geometry(vertices, triangles)
    print("Centroids at main", centroids)
    # Step 4: Compute target divergence and curl (centroid-based)
    div_centroid = centroid_based_divergence(vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges)
    curl_centroid = centroid_based_curl(vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges)
    
    # Step 5: Initial interpolation
    u_initial = initial_interpolation(vertices, triangles, u_centroids)
    
    # Step 6: Calculate initial errors
    init_errors = calculate_errors(vertices, triangles, u_initial, div_centroid, curl_centroid, A_v, edge_geometry, vertex_edges)

    
    
    print("Before optimization:")
    print(f"Divergence mean error: {init_errors['div_mean_error']:.6f}")
    print(f"Curl mean error: {init_errors['curl_mean_error']:.6f}")
    
    # Step 7: Set up and solve optimization problem
    u0 = u_initial.flatten()
    bounds = [(-10, 10)] * len(u0)  # Reasonable bounds for vector components
    
    result = minimize(
        cost_function, u0,
        args=(vertices, triangles, u_centroids, A_v, edge_geometry, vertex_edges, 
              div_centroid, curl_centroid, u_initial, 2.0, 10.0, 20.0),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000, 'ftol': 1e-6}
    )
    
    # Step 8: Extract optimized solution
    u_optimized = result.x.reshape((len(vertices), 2))
    
    final_errors = calculate_errors(vertices, triangles, u_optimized, div_centroid, curl_centroid, A_v, edge_geometry, vertex_edges)
    
    print("\nAfter optimization:")
    print(f"Divergence mean error: {final_errors['div_mean_error']:.6f}")
    print(f"Curl mean error: {final_errors['curl_mean_error']:.6f}")
    
    # Step 10: Visualization
    plt.figure(figsize=(15, 5))
    
    # Original vector field at centroids
    plt.subplot(131)
    plt.triplot(vertices[:,0], vertices[:,1], triangles, 'k-', alpha=0.5)
    plt.quiver(centroids[:,0], centroids[:,1], 
               u_centroids[:,0], u_centroids[:,1], scale=50)
    plt.title("Original Field at Centroids")
    
    # Initial interpolation at vertices
    plt.subplot(132)
    plt.triplot(vertices[:,0], vertices[:,1], triangles, 'k-', alpha=0.5)
    plt.quiver(vertices[:,0], vertices[:,1], 
               u_initial[:,0], u_initial[:,1], scale=50)
    plt.title("Initial Interpolation")
    
    # Optimized interpolation at vertices
    plt.subplot(133)
    plt.triplot(vertices[:,0], vertices[:,1], triangles, 'k-', alpha=0.5)
    plt.quiver(vertices[:,0], vertices[:,1], 
               u_optimized[:,0], u_optimized[:,1], scale=50)
    plt.title("Optimized Interpolation")
    
    plt.tight_layout()
    plt.show()
    
    return init_errors, final_errors

if __name__ == "__main__":
    init_errors, final_errors = main()