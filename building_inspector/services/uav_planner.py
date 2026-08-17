# building_inspector/services/uav_planner.py

import numpy as np
import trimesh
import pyvista as pv
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path, connected_components
from scipy.sparse import csr_matrix
import random
import time

# 遗传算法默认参数
POP_SIZE = 100
GENERATIONS = 500
MUTATION_RATE = 0.2
MAX_EDGE_DIST = 20.0


def apply_2opt(path, dist_matrix):
    # 专门用于消除航线打结的局部优化算法
    path = list(path)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path)):
                if j - i == 1:
                    continue
                n1, n2 = path[i - 1], path[i]
                n3, n4 = path[j - 1], path[j]

                old_dist = dist_matrix[n1, n2] + dist_matrix[n3, n4]
                new_dist = dist_matrix[n1, n3] + dist_matrix[n2, n4]

                if new_dist < old_dist - 1e-5:
                    path[i:j] = path[i:j][::-1]
                    improved = True
    return np.array(path)


def optimize_path_ga(points, mesh):
    print("构建全局安全导航图...")
    num_points = len(points)
    start_time = time.time()

    weighted_points = points.copy()
    weighted_points[:, 1] *= 3.0
    dist_matrix_base = cdist(weighted_points, weighted_points, 'euclidean')
    actual_dist = cdist(points, points, 'euclidean')

    origins, directions, lengths, pairs = [], [], [], []
    for i in range(num_points):
        for j in range(i + 1, num_points):
            vec = points[j] - points[i]
            dist = actual_dist[i, j]
            if dist > 0:
                origins.append(points[i])
                directions.append(vec / dist)
                lengths.append(dist)
                pairs.append((i, j))

    total_ray_checks = len(origins)
    blocked_edges = set()

    if total_ray_checks > 0:
        batch_size = 5000
        locations = []
        index_ray_global = []

        for i in range(0, total_ray_checks, batch_size):
            end_idx = min(i + batch_size, total_ray_checks)
            batch_orig = origins[i:end_idx]
            batch_dir = directions[i:end_idx]
            locs, idxs, _ = mesh.ray.intersects_location(ray_origins=batch_orig, ray_directions=batch_dir)
            if len(locs) > 0:
                locations.extend(locs)
                index_ray_global.extend([idx + i for idx in idxs])

        for loc, global_idx in zip(locations, index_ray_global):
            i, j = pairs[global_idx]
            hit_dist = np.linalg.norm(loc - points[i])
            if 0.5 < hit_dist < lengths[global_idx] - 0.5:
                blocked_edges.add((min(i, j), max(i, j)))

    adj_matrix = np.zeros((num_points, num_points))
    for i in range(num_points):
        for j in range(i + 1, num_points):
            if actual_dist[i, j] < MAX_EDGE_DIST:
                if (min(i, j), max(i, j)) not in blocked_edges:
                    adj_matrix[i, j] = dist_matrix_base[i, j]
                    adj_matrix[j, i] = dist_matrix_base[j, i]

    sparse_adj = csr_matrix(adj_matrix)
    n_components, labels = connected_components(csgraph=sparse_adj, directed=False, return_labels=True)

    if n_components > 1:
        unique_labels, counts = np.unique(labels, return_counts=True)
        main_label = unique_labels[np.argmax(counts)]
        valid_mask = (labels == main_label)

        points = points[valid_mask]
        num_points = len(points)
        adj_matrix = adj_matrix[valid_mask, :][:, valid_mask]
        sparse_adj = csr_matrix(adj_matrix)

    apsp_dist, predecessors = shortest_path(csgraph=sparse_adj, directed=False, return_predecessors=True)
    dist_matrix = apsp_dist

    print("静态矩阵构建完毕，开始矩阵降维寻优...")
    nn_path = [0]
    unvisited = set(range(1, num_points))
    curr = 0
    while unvisited:
        next_point = min(unvisited, key=lambda x: dist_matrix[curr, x])
        nn_path.append(next_point)
        unvisited.remove(next_point)
        curr = next_point
    nn_path = np.array(nn_path)

    population = [nn_path.copy()]
    for _ in range(POP_SIZE - 1):
        population.append(np.random.permutation(num_points))

    best_path = population[0].copy()
    best_dist = float('inf')

    MAX_GENERATIONS = 2000
    PATIENCE = 50
    no_improve_count = 0

    for gen in range(MAX_GENERATIONS):
        fitness = np.zeros(POP_SIZE)
        current_gen_best_dist = float('inf')
        current_gen_best_path = None

        for i in range(POP_SIZE):
            d = np.sum(dist_matrix[population[i][:-1], population[i][1:]])
            fitness[i] = 1.0 / (d + 1e-6)

            if d < current_gen_best_dist:
                current_gen_best_dist = d
                current_gen_best_path = population[i].copy()

        if current_gen_best_dist < best_dist - 1e-4:
            best_dist = current_gen_best_dist
            best_path = current_gen_best_path.copy()
            no_improve_count = 0
        else:
            no_improve_count += 1

        if no_improve_count >= PATIENCE:
            break

        new_population = [best_path]
        while len(new_population) < POP_SIZE:
            t1, t2 = random.sample(range(POP_SIZE), 2)
            p1 = population[t1] if fitness[t1] > fitness[t2] else population[t2]
            t1, t2 = random.sample(range(POP_SIZE), 2)
            p2 = population[t1] if fitness[t1] > fitness[t2] else population[t2]

            start, end = sorted(random.sample(range(num_points), 2))
            child = np.full(num_points, -1)
            child[start:end] = p1[start:end]

            p2_idx = 0
            for i in range(num_points):
                if child[i] == -1:
                    while p2[p2_idx] in child:
                        p2_idx += 1
                    child[i] = p2[p2_idx]

            if random.random() < MUTATION_RATE:
                idx1, idx2 = random.sample(range(num_points), 2)
                child[idx1], child[idx2] = child[idx2], child[idx1]

            new_population.append(child)
        population = new_population
        best_path = apply_2opt(best_path, dist_matrix)

    final_full_path_indices = []
    for k in range(len(best_path) - 1):
        u = best_path[k]
        v = best_path[k + 1]

        segment = []
        curr = v
        while curr != u:
            segment.append(curr)
            curr = predecessors[u, curr]
            if curr < 0:
                break
        segment.reverse()

        if k == 0:
            final_full_path_indices.append(u)
        final_full_path_indices.extend(segment)

    print(f"算法总耗时: {time.time() - start_time:.2f} 秒")
    return points[final_full_path_indices]


# 把前端需要用到的相机参数也加进括号里
def get_advanced_route(model_path, num_points, flight_speed, wall_distance, photos_per_point, camera_angle):
    """
    供网页前端调用的主接口：将坐标点转为网页前端需要的列表字典格式
    """
    print("加载模型...")
    try:
        scene = trimesh.load(model_path, force='scene')
        if hasattr(scene, 'geometry') and len(scene.geometry) > 0:
            mesh = trimesh.util.concatenate([geom for geom in scene.geometry.values()])
        else:
            mesh = scene
    except:
        mesh = trimesh.load(model_path)

    # 把原始模型偏离中心的距离单独记录下来
    offset_x = -mesh.bounds.mean(axis=0)[0]
    offset_y = -mesh.bounds[0][1]
    offset_z = -mesh.bounds.mean(axis=0)[2]

    # 坐标归一化对齐（先移动到中心点 0,0,0，为了让你的墙壁阈值算法正常工作）
    mesh.apply_translation([offset_x, offset_y, offset_z])

    print("提取有效建筑面并构建安全包络...")
    normals = mesh.face_normals
    centers = mesh.triangles_center

    is_wall = (np.abs(normals[:, 1]) < 0.25) & (centers[:, 1] > 1.5)
    is_roof = (normals[:, 1] > 0.8) & (centers[:, 1] > 5.0)
    shell_mesh = mesh.submesh([is_wall | is_roof], append=True)
    shell_mesh.process()

    shell_mesh.vertices += shell_mesh.vertex_normals * wall_distance

    faces_filt = np.c_[np.full(len(shell_mesh.faces), 3), shell_mesh.faces].flatten()
    grid_outer_raw = pv.PolyData(shell_mesh.vertices, faces_filt)
    grid_outer_smooth = grid_outer_raw.smooth(n_iter=100, relaxation_factor=0.1)

    smooth_shell_trimesh = trimesh.Trimesh(vertices=grid_outer_smooth.points, faces=shell_mesh.faces)

    print("生成采样点...")
    viewpoints, _ = trimesh.sample.sample_surface_even(smooth_shell_trimesh, 1000)

    # 使用网页前端传来的动态点数 (num_points)
    kmeans = KMeans(n_clusters=num_points, n_init=10).fit(viewpoints)
    refined_waypoints = kmeans.cluster_centers_

    print("开始寻优...")
    ordered_path = optimize_path_ga(refined_waypoints, mesh)

    # 转换为原系统前端需要的格式
    route = []
    cumulative_time = 0.0

    for i, pt in enumerate(ordered_path):
        if i > 0:
            dist = np.linalg.norm(pt - ordered_path[i - 1])
            time_s = dist / max(flight_speed, 0.1)
        else:
            time_s = 0.0

        cumulative_time += time_s

        # ，把聚类算出来的点，反向平移回真实的 3D 空间！
        real_x = float(pt[0]) - offset_x
        real_y = float(pt[1]) - offset_y
        real_z = float(pt[2]) - offset_z

        route.append({
            "index": i + 1,
            "x": real_x,
            "y": real_y,
            "z": real_z,
            "height": real_y,  # 表格高度也显示真实的真实世界高度
            "distance": float(wall_distance),
            "angle": float(camera_angle),
            "photos": int(photos_per_point),
            "estimated_time_s": round(time_s, 1),
            "cumulative_time_s": round(cumulative_time, 1)
        })

    return route