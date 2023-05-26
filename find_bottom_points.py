from sympy import Point3D, Line3D
from phyloshape.utils.src.vertices_manipulator import unscaled_procrustes
from phyloshape.utils.src.color_manipulator import rgb_to_hex
from typing import Union
import pandas as pd
from copy import deepcopy
from splines import KochanekBartels


def find_middle_line_sp(point_a, point_l1, point_l2):
    """Interesting alternative to the numpy version.

    Parameters
    ----------
    point_a
    point_l1
    point_l2

    Returns
    -------

    """
    # Define point A
    point_a = Point3D(point_a)

    # Define line L
    # L = Line3D(Point3D(x1, y1, z1), Point3D(x2, y2, z2))
    line_l = Line3D(point_l1, point_l2)

    # Find the projection of point A onto line L
    projection = line_l.projection(point_a)

    # Find the midpoint between point A and its projection on line L
    midpoint = point_a.midpoint(projection)

    # Find the direction vector of line L
    direction = line_l.direction

    # Find the equation of the line that is parallel to line L and across the midpoint
    point_next = midpoint + direction
    return Line3D(midpoint, point_next)  # .equation


####
# numpy version
import numpy as np
from numpy.typing import ArrayLike


def find_middle_line(
        point_a: ArrayLike,
        point_l1: ArrayLike,
        point_l2: ArrayLike) -> (ArrayLike, ArrayLike):
    """
    Parameters
    ----------
    point_a
    point_l1
    point_l2

    Returns
    -------

    """
    # Direction vector of line L
    direction_vector = point_l2 - point_l1
    middle_12 = (point_l1 + point_l2) / 2.
    middle_12_a = (middle_12 + point_a) / 2.
    return middle_12_a, direction_vector

    # perpendicular is not required
    # # Point B is the intersection between L and M, which is crossing A and perpendicular to L
    # t = np.dot(point_a - point_l1, horizontal_vector) / np.dot(horizontal_vector, horizontal_vector)
    # point_b = point_l1 + t * horizontal_vector
    # # Point C is the middle point between A and B
    # point_c = (point_a + point_b) / 2
    # return point_c, horizontal_vector


def compile_line_plot(
        line: (ArrayLike, ArrayLike) = None,
        length: float = 5.,
        start_point: ArrayLike = None,
        end_point: ArrayLike = None):
    """
    Parameters
    ----------
    line:
        (point, horizontal_vector). Exclusive with middle_point and end_point
    length
    start_point
    end_point

    Returns
    -------

    """
    if line is not None:
        point, direction_vector = line
    elif start_point is not None and end_point is not None:
        point = (start_point + end_point) / 2.
        direction_vector = end_point - start_point
    else:
        raise ValueError("no values input!")
    unit_direct = direction_vector / sum(direction_vector ** 2) ** 0.5
    half_len = length / 2.
    return point - unit_direct * half_len, point + unit_direct * half_len


import k3d


def show_shape(shape, plot=None):
    if plot is None:
        plot = k3d.plot()
    plot += k3d.mesh(shape.vertices.coords,
                     #side="double",
                     indices=shape.faces.vertex_ids,
                     colors=rgb_to_hex(shape.vertices.colors))
    # don't know why camera is not working
    plot.camera = [2, 2, 4,   # position of the camera in xyz space
                   0, 0, 0,   # the point where camera is currently looking at
                   0, 0, 1]   # orientation (up direction), this vector cannot be [0,0,0]
    return plot


def visualize_points(*input_points, **kwargs):
    plot = kwargs.get("plot", k3d.plot(grid_visible=False))
    # camera_auto_fit=False)
    offset_v = np.array([0, 0, 0])

    # uniform the directions
    if len(input_points) > 1:
        adjusted_points = []
        if kwargs.get("ref_pos", None) is not None:
            ref = kwargs.get("ref_pos")
            for _points in input_points:
                adjusted_points.append(unscaled_procrustes(ref, _points)[1])
        else:
            # use the first object as the reference position
            adjusted_points.extend(unscaled_procrustes(*input_points[:2]))
            for _points in input_points[2:]:
                adjusted_points.append(unscaled_procrustes(input_points[0], _points)[1])
    else:
        adjusted_points = input_points

    for _points in adjusted_points:
        plt_points = k3d.points(_points + offset_v,
                                point_size=kwargs.get("point_size", 0.2),
                                shader="flat",
                                color=kwargs.get("color", None))
        plot += plt_points
        offset_v[0] = offset_v[0] + kwargs.get("xgap", 2)
    return plot


# def add_line_to_matplot(line: (ArrayLike, ArrayLike),
#                         axes):
#     """
#
#     Parameters
#     ----------
#     line:
#         (middle_point, horizontal_vector)
#     axes
#
#     Returns
#     -------
#
#     """
#     middle_point, direction_v = line
#     scl = np.linspace(-10, 10, num=100)
#     x = middle_point[0] + scl * direction_v[0]
#     y = middle_point[1] + scl * direction_v[1]
#     z = middle_point[2] + scl * direction_v[2]
#     axes.plot(x, y, z)


def line_triangle_intersection(
        line_point: ArrayLike,
        direction_vector: ArrayLike,
        triangle_vertices: ArrayLike) -> Union[ArrayLike, None]:
    """Calculate the intersection between a line and a triangle in 3D space.

    Parameters
    ----------
    line_point:
        A point on the line (x, y, z).
    direction_vector
        The direction vector of the line (x, y, z).
    triangle_vertices
        The vertices of the triangle [(x1, y1, z1), (x2, y2, z2), (x3, y3, z3)].

    Returns
    -------
    intersection:
        The point of intersection (x, y, z) or None if there is no intersection.
    """
    # Calculate the normal vector of the triangle plane
    v1 = triangle_vertices[1] - triangle_vertices[0]
    v2 = triangle_vertices[2] - triangle_vertices[0]
    normal = np.cross(v1, v2)

    # Check if the line is parallel to the triangle plane
    if np.dot(normal, direction_vector) == 0:
        return None

    # Calculate the distance from the line point to the triangle plane
    d = np.dot(normal, triangle_vertices[0] - line_point) / np.dot(normal, direction_vector)

    # Calculate the point of intersection between the line and the triangle plane
    intersection = line_point + d * direction_vector

    # Check if the point of intersection is inside the triangle
    edge1 = triangle_vertices[1] - triangle_vertices[0]
    edge2 = triangle_vertices[2] - triangle_vertices[1]
    edge3 = triangle_vertices[0] - triangle_vertices[2]

    try:  # TODO specify the input dtype
        c1 = np.cross(edge1, intersection - triangle_vertices[0])
    except Exception as e:
        print(edge1, intersection, triangle_vertices[0])
        print(type(edge1), type(intersection), type(triangle_vertices[0]))
        raise e

    c2 = np.cross(edge2, intersection - triangle_vertices[1])
    c3 = np.cross(edge3, intersection - triangle_vertices[2])

    if (np.dot(normal, c1) >= 0) and (np.dot(normal, c2) >= 0) and (np.dot(normal, c3) >= 0):
        return intersection
    else:
        return None


def approximate_zero(val):
    return abs(val) < 1e-6


def find_bottom_point(point_a, point_l1, point_l2, local_triangle_list):
    point, direction_vector = find_middle_line(point_a, point_l1, point_l2)
    # find intersections
    # use arbitrary length
    length_threshold = max(np.linalg.norm(point_a - point_l1), np.linalg.norm(point_a - point_l2))
    inters_1, inters_2 = find_side_intersection(point, direction_vector, local_triangle_list, point_a, length_threshold)
    # get the bottom point
    middle_intersect = (inters_1 + inters_2) / 2
    return 2 * middle_intersect - point_a


def find_side_intersection(
        middle_point,
        horizontal_vector,
        local_triangle_list,
        top_point,
        length_threshold: float,
        auto_fill: bool = False):
    """

    Parameters
    ----------
    middle_point
    horizontal_vector
    local_triangle_list
    top_point
        limit the searching scope to be within length_threshold around top_point
    length_threshold
        limit the searching scope to be within length_threshold around top_point
    auto_fill:
        if only one point was found, automatically fill the other one using symmetry.
    Returns
    -------

    """
    intersections = []
    for triangle in local_triangle_list:
        intersection_point = line_triangle_intersection(middle_point, horizontal_vector, triangle)
        if intersection_point is not None:
            for previous_p in intersections:
                # cannot be an existing point
                if approximate_zero(np.linalg.norm(previous_p - intersection_point)):
                    break
                # cannot be far away, otherwise it may be irrelevant
                elif np.linalg.norm(intersection_point - top_point) > length_threshold:
                    break
            else:
                intersections.append(intersection_point)
    # there must be two points the two sides
    if auto_fill:
        assert len(intersections) >= 1, "There must be at least one intersecting point!\n" \
                                        "intersections: {}\n" \
                                        "top_point: {}\n" \
                                        "middle_point: {}".format(intersections, top_point, middle_point)
    else:
        assert len(intersections) >= 2, "There must be at least two intersecting points!\n" \
                                        "intersections: {}\n" \
                                        "top_point: {}\n" \
                                        "middle_point: {}".format(intersections, top_point, middle_point)
    # separate sides by np.dot
    inters_1 = None
    len_1 = np.inf
    inters_2 = None
    len_2 = np.inf
    for inter_ in intersections:
        inter_vect = inter_ - middle_point
        #
        if np.dot(horizontal_vector, inter_vect) > 0:  # < 90 degree, same direction
            if inters_1 is None:
                inters_1 = inter_
            else:
                # find the closest
                inter_len = np.linalg.norm(inter_vect)
                if inter_len < len_1:
                    inters_1 = inter_
                    len_1 = inter_len
        else:
            if inters_2 is None:
                inters_2 = inter_
            else:
                inter_len = np.linalg.norm(inter_vect)
                if inter_len < len_2:
                    inters_2 = inter_
                    len_2 = inter_len
    if auto_fill:
        if inters_1 is None:
            inters_1 = 2 * middle_point - inters_2
        else:
            inters_2 = 2 * middle_point - inters_1
    else:
        assert inters_1 is not None and inters_2 is not None, \
            "There must be at least two valid intersecting points!\n" \
            "inters_1: {}\n" \
            "inters_2: {}\n" \
            "intersections: {}\n" \
            "top_point: {}\n" \
            "middle_point: {}".format(inters_1, inters_2, intersections, top_point, middle_point)
    return inters_1, inters_2


def find_new_top_bottom_points(shape, shape_kdtree, manual_lm_beak):
    # from scipy.spatial import KDTree
    # shape_kdtree = KDTree(crano.vertices.coords)

    simple_middle = []

    group_ids = manual_lm_beak["Group_ID"].unique()
    new_top_bottom = pd.DataFrame(columns=['Group_ID', 'Location', 'Type', 'X', 'Y', 'Z'])
    for group_id in group_ids:
        group_info = manual_lm_beak[manual_lm_beak["Group_ID"] == group_id]
        if len(group_info) == 2:
            new_top_bottom = pd.concat([new_top_bottom, group_info])
        else:
            top_pt, left_pt, right_pt = np.array([]), np.array([]), np.array([])
            for idx, row in group_info.iterrows():
                if row["Type"].endswith("top"):
                    top_pt = np.array(row.iloc[3:6], dtype=np.float64)
                    # record the top
                    new_top_bottom.loc[len(new_top_bottom)] = row
                elif row["Type"].endswith("left"):
                    left_pt = np.array(row.iloc[3:6], dtype=np.float64)
                elif row["Type"].endswith("right"):
                    right_pt = np.array(row.iloc[3:6], dtype=np.float64)
            # record for comparison
            simple_middle.append((left_pt + right_pt) / 2.)
            # looking for the bottom point
            # get a piece of crano
            left_middle = (top_pt + left_pt) / 2.
            right_middle = (top_pt + right_pt) / 2.
            left_dm = sum((top_pt - left_pt) ** 2) ** 0.5
            right_dm = sum((top_pt - right_pt) ** 2) ** 0.5
            left_idx = shape_kdtree.query_ball_point(left_middle, left_dm)
            right_idx = shape_kdtree.query_ball_point(right_middle, right_dm)
            local_idx = list(set(left_idx) | set(right_idx))
            local_piece = shape.grab_a_piece(local_idx)
            # find the bottom
            triangles = [local_piece.vertices.coords[face] for face in local_piece.faces.vertex_ids]
            bottom_pt = find_bottom_point(top_pt, left_pt, right_pt, triangles)
            #
            duplicate_last = deepcopy(new_top_bottom.iloc[-1])
            duplicate_last["Type"] = "secondary_auxiliary_landmark_bottom"
            duplicate_last.iloc[3:6] = bottom_pt
            new_top_bottom.loc[len(new_top_bottom)] = duplicate_last
    return new_top_bottom


def gen_spline_points(top_bottom_df: pd.DataFrame) -> (ArrayLike, ArrayLike):
    #
    top_rows = top_bottom_df[top_bottom_df["Type"].str.endswith("_top")]
    top_points = np.array(top_rows.iloc[:, 3:6], dtype=np.float64)
    top_spline = KochanekBartels(top_points)
    top_steps = np.linspace(0, top_spline.grid[-1], 30)
    top_spline_points = np.array([top_spline.evaluate(_st) for _st in top_steps])
    # plot_crano += k3d.points(top_spline_points, point_size=0.001)
    # plot_crano += k3d.line(top_spline_points, width=0.001)
    # plot_crano
    #
    bottom_rows = top_bottom_df[top_bottom_df["Type"].str.endswith("_bottom")]
    bottom_points = np.array(bottom_rows.iloc[:, 3:6], dtype=np.float64)
    bottom_spline = KochanekBartels(bottom_points)
    bottom_steps = np.linspace(0, bottom_spline.grid[-1], 30)
    bottom_spline_points = np.array([bottom_spline.evaluate(_st) for _st in bottom_steps])
    # plot_crano += k3d.points(bottom_spline_points, point_size=0.001)
    # plot_crano += k3d.line(bottom_spline_points, width=0.001)
    # plot_crano
    return top_spline_points, bottom_spline_points


def test():
    point_a = np.array([0, 0, 2], dtype=np.float32)
    point_l1 = np.array([1, 0, 0], dtype=np.float32)
    point_l2 = np.array([-1, 0, 0], dtype=np.float32)
    triangle = np.array([[0.5, -1, 0], [0.5, 1, 0], [0.5, 0, 2]], dtype=np.float32)
    # triangle_indices = [[0, 1, 2]]

    res_line = find_middle_line(point_a, point_l1, point_l2)
    assert [list(res_line[0]), list(res_line[1])] == [[0., 0., 1.], [-2.,  0.,  0.]]
    intersection = line_triangle_intersection(*res_line, triangle)
    assert list(intersection) == [0.5, 0., 1.]
    # TODO add test.ipynb function here

