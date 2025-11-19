#! /usr/bin/env python
import numpy as np
from find_bottom_points import *
from phyloshape.shape import Shape
from scipy.spatial import KDTree
from scipy.optimize import minimize
import pandas as pd
from splines import Natural


def approximate_zero(val):
    return abs(val) < 1e-6


def line_plane_intersection(plane_point, plane_normal, line_point1, line_point2):
    # Calculate line direction
    line_dir = line_point2 - line_point1
    # Calculate intersection point
    t = np.dot(plane_normal, (plane_point - line_point1)) / np.dot(plane_normal, line_dir)
    intersection = line_point1 + t * line_dir
    return intersection


def triangle_plane_intersection(plane_points, triangle_points):
    # calculate normal vector of plane
    normal = plane_norm_vector(plane_points=plane_points)

    # derive equation of plane
    d = -np.dot(normal, plane_points[0])

    # cache point-plane distance
    dists = np.dot(normal, triangle_points.T) + d

    # if the triangle was on the plane
    if np.count_nonzero(approximate_zero(dists)) == 3:
        return triangle_points.copy()
    else:
        # check if triangle edges intersect with plane
        intersections = []
        for i in range(3):
            j = (i + 1) % 3
            p1 = triangle_points[i]
            p2 = triangle_points[j]
            # if the first point is on the plane
            if approximate_zero(dists[i]):
                intersections.append(p1)
            # if the other point is on the plane, add the next point in loop and skip intersection point calculation
            if approximate_zero(dists[j]):
                continue
            else:
                # check if two vertices are on opposite sides of the plane
                if dists[i] * dists[j] < 0:
                    # Calculate intersection point
                    intersection = line_plane_intersection(plane_points[0], normal, p1, p2)
                    intersections.append(intersection)
    # TODO single vertex result should be ignored in the downstream calculation
    return intersections


def rotate_vectors(
        vectors,
        axes,
        angles):
    """
    Parameters
    ----------
    vectors
    axes
        will be normalized in this function
    angles

    Returns
    -------

    """
    # normalize
    axes = axes / np.linalg.norm(axes, axis=1)[:, np.newaxis]
    # prepare the rotation matrices
    cos_s = np.cos(angles)
    sin_s = np.sin(angles)
    i_c = 1 - cos_s
    a_x, a_y, a_z = axes.T
    rotation_matrices = \
        np.array([[a_x * a_x * i_c + cos_s,       a_x * a_y * i_c - a_z * sin_s, a_x * a_z * i_c + a_y * sin_s],
                  [a_y * a_x * i_c + a_z * sin_s, a_y * a_y * i_c + cos_s,       a_y * a_z * i_c - a_x * sin_s],
                  [a_z * a_x * i_c - a_y * sin_s, a_z * a_y * i_c + a_x * sin_s, a_z * a_z * i_c + cos_s      ]]).T

    # Rotate the vectors
    return np.einsum('ijk,ik->ij', rotation_matrices, vectors)


# def find_side_angle_core_function(
#         angles,
#         top_points,
#         bottom_points,
#         shape: Shape):
#     """The current implementation fixed the top and bottom points, but wiggle the right and left points,
#     to minimize the
#     a) sum of the neighboring differences between consecutive side points
#
#     Parameters
#     ----------
#     angles:
#         shift from the forward direction [pi*1/3 ~ pi*2/3]
#     top_points
#     bottom_points
#     shape
#     neighbor_penalty_scale:
#         the larger the more penalty on the neighboring difference. smooth the changes.
#
#     Returns
#     -------
#
#     """
#     len_groups = len(top_points)
#     middle_points = (top_points + bottom_points) / 2.
#     # the default direction was defined by the sequential points
#     forward_direction = [middle_points[min(len_groups - 1, j + 1)] - middle_points[max(0, j - 1)]
#                          for j in range(len_groups)]
#     # axes for rotation
#     axes = top_points - bottom_points
#     # Rotate the vectors
#     horizontal_vectors = rotate_vectors(forward_direction, axes, angles)
#
#     # build the KDtree
#     height = np.linalg.norm(axes, axis=1)  # set the radii to be the height to expand the grap scope a little bit
#     shape_kdtree = KDTree(shape.vertices.coords)
#     local_idx = shape_kdtree.query_ball_point(middle_points, height * 2)
#
#     # find the intersections
#     side_points_list = []
#     for go_group in range(len_groups):
#         local_piece = shape.grab_a_piece(local_idx[go_group])
#         local_triangles = [local_piece.vertices.coords[face] for face in local_piece.faces.vertex_ids]
#         try:
#             side_points = find_side_intersection(middle_point=middle_points[go_group],
#                                                  horizontal_vector=horizontal_vectors[go_group],
#                                                  local_triangle_list=local_triangles,
#                                                  top_point=top_points[go_group],
#                                                  length_threshold=height[go_group],
#                                                  auto_fill=True)
#         except AssertionError as e:
#             if "There must be" in str(e):
#                 # TODO the local_piece may be too small sometimes
#                 print("error in go_group" + str(go_group))
#                 # return local_piece
#                 raise e
#             else:
#                 raise e
#         side_points_list.append(side_points)
#
#     neighbor_changes = compute_neighbor_changes(side_points_list)
#
#     return neighbor_changes


def compute_neighbor_changes(side_points_list):
    neighbor_changes = 0.
    for go_group in range(1, len(side_points_list) - 1):
        side_g1_1, side_g1_2 = side_points_list[go_group - 1]
        side_g2_1, side_g2_2 = side_points_list[go_group]
        side_g3_1, side_g3_2 = side_points_list[go_group + 1]
        change_1 = np.linalg.norm(side_g3_1 - side_g2_1) - np.linalg.norm(side_g2_1 - side_g1_1)
        change_2 = np.linalg.norm(side_g3_2 - side_g2_2) - np.linalg.norm(side_g2_2 - side_g1_2)
        neighbor_changes += change_1 ** 2 + change_2 ** 2
    return neighbor_changes


# def find_side_angle_core_function(
#         angles,
#         forward_direction,
#         axes,
#         triangles_groups,
#         middle_points,
#         top_points,
#         height,
#         neighbor_penalty_scale: float = 0.1):
#     """The current implementation fixed the top and bottom points, but wiggle the right and left points,
#     to minimize the
#     a) wide of the cross section, and
#     b) sum of the neighboring differences between consecutive side points
#
#     Parameters
#     ----------
#     angles:
#         shift from the forward direction [pi*1/3 ~ pi*2/3]
#     top_points
#     neighbor_penalty_scale:
#         the larger the more penalty on the neighboring difference. smooth the changes.
#     # strategy:
#     #     1. two ends of a, then minimize b only
#     #     2. a + b (two much computational burden)
#
#     Returns
#     -------
#
#     """
#     len_groups = len(top_points)
#     # Rotate the vectors
#     horizontal_vectors = rotate_vectors(forward_direction, axes, angles)
#
#     # find the intersections
#     sum_len = 0.
#     side_points_list = []
#     for go_group in range(len_groups):
#         local_triangles = triangles_groups[go_group]
#         try:
#             side_points = find_side_intersection(middle_point=middle_points[go_group],
#                                                  horizontal_vector=horizontal_vectors[go_group],
#                                                  local_triangle_list=local_triangles,
#                                                  top_point=top_points[go_group],
#                                                  length_threshold=height[go_group],
#                                                  auto_fill=True)
#         except AssertionError as e:
#             if "There must be" in str(e):
#                 # TODO the local_piece may be too small sometimes
#                 print("error in go_group" + str(go_group))
#                 # return local_piece
#                 raise e
#             else:
#                 raise e
#         sum_len += np.linalg.norm(side_points[0] - side_points[1])
#         side_points_list.append(side_points)
#
#     neighbor_changes = compute_neighbor_changes(side_points_list)
#
#     return sum_len + neighbor_penalty_scale * neighbor_changes

def get_local_triangles(shape, local_vs, ):
    local_piece = shape.grab_a_piece(local_vs)
    local_triangles = [local_piece.vertices.coords[face] for face in local_piece.faces.vertex_ids]
    return local_triangles


def get_side_points(
        top_points,
        bottom_points,
        shape: Shape,
        shape_kdtree,
        # neighbor_penalty_scale: int = 0.1
) -> (ArrayLike, ArrayLike):
    """

    Parameters
    ----------
    top_points
    bottom_points
    shape
    shape_kdtree
    # neighbor_penalty_scale:
    #     the larger the more penalty on the neighboring difference. smooth the changes.

    Returns
    -------
    """
    len_groups = len(top_points)
    assert len(top_points) == len(bottom_points)
    initial_angles = np.ones(len_groups) * np.pi / 2
    bounds = [(np.pi*1/3, np.pi*2/3)] * len_groups

    middle_points = (top_points + bottom_points) / 2.
    # the default direction was defined by the sequential points
    forward_direction = [middle_points[min(len_groups - 1, j + 1)] - middle_points[max(0, j - 1)]
                         for j in range(len_groups)]
    # axes for rotation
    axes = top_points - bottom_points
    # build the KDtree
    height = np.linalg.norm(axes, axis=1)  # set the radii to be the height to expand the grap scope a little bit
    # shape_kdtree = KDTree(shape.vertices.coords)
    local_idx = shape_kdtree.query_ball_point(middle_points, height * 2)
    # TODO can be further optimized by only including the potential triangles
    local_triangles_groups = []
    for go_group in range(len_groups):
        local_triangles_groups.append(get_local_triangles(shape=shape, local_vs=local_idx[go_group]))
        # local_piece = shape.grab_a_piece(local_idx[go_group])
        # local_triangles = [local_piece.vertices.coords[face] for face in local_piece.faces.vertex_ids]
        # local_triangles_groups.append(local_triangles)

    # disabled due to computational intensive
    # result = minimize(find_side_angle_core_function, initial_angles,
    #                   bounds=bounds,
    #                   args=(forward_direction,
    #                         axes,
    #                         local_triangles_groups,
    #                         middle_points,
    #                         top_points,
    #                         height,
    #                         neighbor_penalty_scale))

    # scipy optimizer never finish, use theta=1/2*pi instead
    side_points_list = []
    for go_group in range(len_groups):
        local_triangles = local_triangles_groups[go_group]
        try:
            horizontal_vectors = rotate_vectors(forward_direction, axes, initial_angles[go_group])
            side_points = find_side_intersection(middle_point=middle_points[go_group],
                                                 horizontal_vector=horizontal_vectors[go_group],
                                                 local_triangle_list=local_triangles,
                                                 top_point=top_points[go_group],
                                                 length_threshold=height[go_group],
                                                 auto_fill=True)
        except AssertionError as e:
            if "There must be" in str(e):
                # TODO the local_piece may be too small sometimes
                print("error in go_group" + str(go_group))
                # return local_piece
                raise e
            else:
                raise e
        side_points_list.append(side_points)
    # Print the result
    return np.array([side_[0] for side_ in side_points_list]), \
        np.array([side_[1] for side_ in side_points_list])


def gen_points_in_perimeter(
        top_points,
        bottom_points,
        side_1_points,
        side_2_points,
        shape=None,
        n_steps: int = 20,
):
    new_points = []
    steps = np.linspace(0, 4, n_steps)
    for points_group in np.stack([top_points, side_1_points, bottom_points, side_2_points], axis=1):
        natural_curve = Natural(points_group, endconditions="closed")
        # TODO: use the interception with triangles, curve
        middle_point = np.average(points_group, axis=0)
        new_points.append(np.array([natural_curve.evaluate(_st) for _st in steps]))
    return new_points


def get_beak_points(
        manual_landmarks_df: pd.DataFrame,
        shape,
        shape_kdtree,
        num_points: int = 30
):
    """
    Parameters
    ----------
    manual_landmarks_df
    shape
    shape_kdtree
    num_points
        number of points per ray

    Returns
    -------

    """
    manual_landmarks_beak_df = manual_landmarks_df[manual_landmarks_df["Location"] == "beak"]
    new_tb_df = find_new_top_bottom_points(
        shape=shape,
        shape_kdtree=shape_kdtree,
        manual_lm_beak=manual_landmarks_beak_df)
    top_points, bottom_points = gen_spline_points(
        here_df=new_tb_df,
        num_points=num_points)
    side_1_points, side_2_points = get_side_points(
        top_points=top_points,
        bottom_points=bottom_points,
        shape=shape,
        shape_kdtree=shape_kdtree)
    return top_points, bottom_points, side_1_points, side_2_points


from scipy.interpolate import splprep, splev, BSpline


def smooth_points_using_scipy(in_values: ArrayLike):
    # use scipy.interpolate here; TODO, uniform the dependencies later
    tck, u = splprep(in_values.T, s=int(len(in_values) / 2))  # Generate function out of provided points, default k = 3
    return np.array(splev(u, tck)).T  # Creating spline points


def get_galea_points(
        manual_landmarks_df: pd.DataFrame,
        shape,
        shape_kdtree,
        num_ray_points: int = 30,
        num_fan_points: int = 15):
    new_tb_df = manual_landmarks_df[manual_landmarks_df["Location"] == "galea"]
    # new_tb_df = find_new_top_sides_points(manual_lm_galea=manual_landmarks_galea_df)
    top_points, right_points, left_points = gen_spline_points(
        here_df=new_tb_df,
        keys=["_top", "_right", "_left"],
        num_points=num_ray_points)
    # TODO: sample more densely
    # TODO: add angle to capture mesh info
    measure_pos = 1./4.5
    directions = []
    intermediate_points = []
    for go_g, (right_p, top_p, left_p) in enumerate(zip(right_points, top_points, left_points)):
        directions.append(left_p - right_p)
        # quarter
        intermediate_points.append((1 - measure_pos) * top_p + measure_pos * (right_p + left_p) / 2)
    # smooth the directions  # and intermediate_points
    # print("old directions:", np.array(directions))
    directions = smooth_points_using_scipy(np.array(directions))
    # print("new directions:", directions)
    # print("old quarters:", np.array(intermediate_points))
    # intermediate_points = smooth_points_using_scipy(np.array(intermediate_points))
    # print("new intermediates:", intermediate_points)
    ##
    new_points = []
    for go_g, (right_p, top_p, left_p) in enumerate(zip(right_points, top_points, left_points)):
        radius = (np.linalg.norm(top_p - right_p) + np.linalg.norm(top_p - left_p)) / 2
        triangles = get_local_triangles(shape=shape, local_vs=shape_kdtree.query_ball_point(top_p, radius))
        try:
            side_points = find_side_intersection(middle_point=intermediate_points[go_g],
                                                 horizontal_vector=directions[go_g],
                                                 local_triangle_list=triangles,
                                                 top_point=top_p,
                                                 length_threshold=radius / 1.5,
                                                 auto_fill=True)
        except AssertionError as e:
            if "There must be" in str(e):
                # TODO the local_piece may be too small sometimes
                print("error in go_group" + str(go_g))
                # return local_piece
                raise e
            else:
                raise e
        point_group = left_p, side_points[0], top_p, side_points[1], right_p
        new_points.extend(natural_resample(point_group, num_points=num_fan_points))
    # return top_points, right_points, left_points
    return new_points


# def adjust_to_mesh(
#         start_points,
#         angles, shape,
#         shape_kdtree,
#         radias):
#     # TODO
#     pass


def get_lobe_points(
        manual_landmarks_df: pd.DataFrame,
        shape,
        shape_kdtree,
        num_ray_points: int = 20,
        num_fan_points: int = 30):
    lobe_points = []
    lobe_angles = []
    for lobe_part in {"left", "mid", "right"}:
        new_tb_df = manual_landmarks_df[manual_landmarks_df["Location"] == "{}_lobe".format(lobe_part)]
        ray_point_groups, ray_angle_groups = gen_lobe_points_and_perpendiculars(
            shape=shape, shape_kdtree=shape_kdtree, here_df=new_tb_df, num_points=num_ray_points)
        # test_rays = [[[1, "angle1"], [2, "angle2"], [3, "angle3"]],
        #              [[4, "angle4"], [5, "angle5"], [6, "angle6"]],
        #              [[7, "angle7"], [8, "angle8"], [9, "angle9"]],
        #              [[10, "angle10"], [11, "angle11"], [12, "angle12"]]]
        for contour_points, contour_angles in zip(zip(*ray_point_groups), zip(*ray_angle_groups)):
            c_points = natural_resample(contour_points, num_points=num_fan_points)
            c_angles = natural_resample(contour_angles, num_points=num_fan_points)
            lobe_points.extend(c_points)
            lobe_angles.extend(c_angles)
            # adjust_to_mesh()
        # TODO use angles to capture model detailed contours;
        #  current implementation only use the information of manual landmarks
    return lobe_points, lobe_angles


def test_triangle_plane_intersection():
    # plane_points = np.array([(x0, y0, z0), (x1, y1, z1), (x2, y2, z2)])
    plane_points = np.array([(4, 0, 0), (0, 4, 0), (0, 0, 1)], dtype=np.float64)
    # triangle_points = np.array([(x3, y3, z3), (x4, y4, z4), (x5, y5, z5)])
    triangle_points1 = np.array([(4, 0, 1), (4, 0, -1), (0, 0, 0)], dtype=np.float64)
    triangle_points2 = np.array([(4, 0, 0), (0, 3, 0), (0, 0, 2)], dtype=np.float64)
    triangle_points3 = np.array([(4, 0, 0), (0, 3, 0), (0, 0, -4)], dtype=np.float64)
    triangle_points4 = np.array([(3, 0, 0), (0, 3, 0), (0, 0, -4)], dtype=np.float64)

    # normal intersection case
    intersections1 = triangle_plane_intersection(plane_points, triangle_points1)
    assert intersections1 == [np.array([4., 0., 0.]), np.array([2., 0., 0.5])]

    # one point is on the plane, the opposite edge intersects the plane
    intersections2 = triangle_plane_intersection(plane_points, triangle_points2)
    assert intersections2 == [np.array([4., 0., 0.]), np.array([0., 2.4, 0.4])]

    # only one point is on the plane, no other intersections
    intersections3 = triangle_plane_intersection(plane_points, triangle_points3)
    assert intersections3 == [np.array([4., 0., 0.])]

    # no intersection
    intersections4 = triangle_plane_intersection(plane_points, triangle_points4)
    assert intersections4 == []

#Generates semi-landmarks around the tube area based on manual landmarks 
def get_tube_points(
        manual_landmarks_df: pd.DataFrame,
        shape,
        shape_kdtree,
        num_points: int = 30
):

#Tube landmarks from the CSV
    manual_landmarks_tube_df = manual_landmarks_df[manual_landmarks_df["Location"] == "tube"] 
    new_tb_df = find_new_top_bottom_points(
        shape=shape,
        shape_kdtree=shape_kdtree,
        manual_lm_beak=manual_landmarks_tube_df)
    
    #Using the new top and bottom points to generate semi-landmarks
    top_points, bottom_points = gen_spline_points(
        here_df=manual_landmarks_tube_df,
        num_points=num_points)
    
    #Find side point, casts lines perpendicular        
    side_1_points, side_2_points = get_side_points(
        top_points=top_points,
        bottom_points=bottom_points,
        shape=shape,
        shape_kdtree=shape_kdtree)
    
    #Return the points in the order: top, bottom, side 1, side 2
    return top_points, bottom_points, side_1_points, side_2_points