from sympy import Point3D, Line3D
from phyloshape.utils.src.vertices_manipulator import unscaled_procrustes
from phyloshape.utils.src.color_manipulator import rgb_to_hex
from typing import Union, List, Tuple
import pandas as pd
from copy import deepcopy
from splines import KochanekBartels, Natural


def natural_resample(in_points, num_points, closed=False):
    kwargs = {"endconditions": "closed"} if closed else {}
    point_spline = Natural(in_points, **kwargs)
    here_steps = np.linspace(0, point_spline.grid[-1], num_points)
    return np.array([point_spline.evaluate(_st) for _st in here_steps])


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


def plane_norm_vector(plane_points):
    # calculate normal vector of plane
    v1 = plane_points[1] - plane_points[0]
    v2 = plane_points[2] - plane_points[0]
    return np.cross(v1, v2)


def plane_standard_norm_vector(plane_points):
    # standardize the normal vector
    normal = plane_norm_vector(plane_points)
    return normal / np.linalg.norm(normal)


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
    normal = plane_norm_vector(triangle_vertices)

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
        # TODO automatically increase the length_threshold?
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

    # record for comparison
    # simple_middle = []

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
                    top_pt = row.loc[['X', 'Y', 'Z']].values.astype(np.float64)
                    # record the top
                    new_top_bottom.loc[len(new_top_bottom)] = row
                elif row["Type"].endswith("left"):  # and "auxiliary" in row["Type"]:    TODO: set style
                    left_pt = row.loc[['X', 'Y', 'Z']].values.astype(np.float64)
                elif row["Type"].endswith("right"):  # and "auxiliary" in row["Type"]:   TODO: set style
                    right_pt = row.loc[['X', 'Y', 'Z']].values.astype(np.float64)

            # record for comparison
            # simple_middle.append((left_pt + right_pt) / 2.)

            # looking for the bottom point
            # get a piece of crano
            try:
                left_middle = (top_pt + left_pt) / 2.
                right_middle = (top_pt + right_pt) / 2.
            except ValueError as e:
                print("invalid assignment of left and right for beak, which should start with auxiliary!")
                raise e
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
            duplicate_last.loc[['X', 'Y', 'Z']] = bottom_pt
            new_top_bottom.loc[len(new_top_bottom)] = duplicate_last
    return new_top_bottom


def closest_on_line(point_a, line):
    v = line[1] - line[0]
    w = point_a - line[0]
    t = np.dot(w, v) / np.dot(v, v)
    return line[0] + t * v


def find_point_on_segment(point_a, segment, dist):
    """Given a point point_a=(x0, y0, z0), and segment sgmt=((x1, y1, z1), (x2, y2, z2)).
    First, find the point_a's closest point `B` on line `sgmt` using np.cross.
    Then use `B` to find the point `C` in the line that is of distance `dist` between A,
        using point_c = point_b+unit_vector_of_segment*np.sqrt(dist**2-d_ab**2)
    In the end, return all candidate C points after checking if they are on sgmt.

    Parameters
    ----------
    point_a
    segment
    dist

    Returns
    -------

    """
    point_b = closest_on_line(point_a, line=segment)
    d_ab = np.linalg.norm(point_b - point_a)
    unit_vector_of_segment = (segment[1] - segment[0]) / np.linalg.norm(segment[1] - segment[0])

    d_bc = np.sqrt(dist ** 2 - d_ab ** 2)
    candidate_pts = []
    for unit_direct in (1, -1):
        point_c = point_b + unit_vector_of_segment * d_bc * unit_direct
        # Check if point_c is within the segment
        if np.dot(point_c - segment[0], point_c - segment[1]) < 0:
            candidate_pts.append(point_c)
    return candidate_pts


def find_another_side_for_galea(top, side1, side2_1, side2_2):
    new_side2_candidates = find_point_on_segment(
        point_a=top,
        segment=np.array([side2_1, side2_2]),
        dist=np.linalg.norm(side1 - top))
    assert bool(len(new_side2_candidates)), "no valid side2 point found!"
    if len(new_side2_candidates) == 1:
        return new_side2_candidates[0]
    else:
        new_side2_1, new_side2_2 = new_side2_candidates
        len_angle1 = np.linalg.norm(new_side2_1 - side1)
        len_angle2 = np.linalg.norm(new_side2_2 - side1)
        # pick the one with a smaller angle; or reference angle as a parameter
        if len_angle1 < len_angle2:
            return new_side2_1
        else:
            return new_side2_2


def find_new_top_sides_points(manual_lm_galea):
    """Deprecated due to difficult manual landmarking

    Parameters
    ----------
    manual_lm_galea

    Returns
    -------

    """
    # from scipy.spatial import KDTree
    # shape_kdtree = KDTree(crano.vertices.coords)

    group_ids = manual_lm_galea["Group_ID"].unique()
    new_top_sides = pd.DataFrame(columns=['Group_ID', 'Location', 'Type', 'X', 'Y', 'Z'])
    for group_id in group_ids:
        group_info = manual_lm_galea[manual_lm_galea["Group_ID"] == group_id]
        if len(group_info) == 3:
            new_top_sides = pd.concat([new_top_sides, group_info])
        else:
            top_pt, left_pts, right_pts = np.array([]), [], []
            left_rows = []
            right_rows = []
            for idx, row in group_info.iterrows():
                if row["Type"].endswith("top"):
                    top_pt = row.loc[['X', 'Y', 'Z']].values.astype(np.float64)
                    # record the top
                    new_top_sides.loc[len(new_top_sides)] = row
                elif "left" in row["Type"]:  # and "auxiliary" in row["Type"]:
                    left_pts.append(row.loc[['X', 'Y', 'Z']].values.astype(np.float64))
                    left_rows.append(row)
                elif "right" in row["Type"]:  # and "auxiliary" in row["Type"]:
                    right_pts.append(row.loc[['X', 'Y', 'Z']].values.astype(np.float64))
                    right_rows.append(row)

            assert len(left_pts) > 0 and len(right_pts) > 0
            assert len(left_pts) + len(right_pts) == 3
            # looking for one of the side point using auxiliary points
            if len(left_pts) > 1:
                side2_pt = find_another_side_for_galea(
                    top=top_pt, side1=right_pts[0], side2_1=left_pts[0], side2_2=left_pts[1])
                # record the single aux one
                new_top_sides.loc[len(new_top_sides)] = right_rows[0]
                # create new row for the secondary aux
                duplicate_last = deepcopy(new_top_sides.iloc[-1])
                duplicate_last["Type"] = "secondary_auxiliary_landmark_left"
            else:
                side2_pt = find_another_side_for_galea(
                    top=top_pt, side1=left_pts[0], side2_1=right_pts[0], side2_2=right_pts[1])
                # record the single aux one
                new_top_sides.loc[len(new_top_sides)] = left_rows[0]
                # create new row for the secondary aux
                duplicate_last = deepcopy(new_top_sides.iloc[-1])
                duplicate_last["Type"] = "secondary_auxiliary_landmark_right"
            duplicate_last.loc[['X', 'Y', 'Z']] = side2_pt
            new_top_sides.loc[len(new_top_sides)] = duplicate_last
    return new_top_sides


def gen_lobe_points_and_perpendiculars(
        shape,
        shape_kdtree,
        here_df,
        num_points: int = 30):
    # for faster searching across faces
    vid_to_faces = {}
    for fc_idx, v_triple in enumerate(shape.faces.vertex_ids):
        for v_idx in v_triple:
            if v_idx not in vid_to_faces:
                vid_to_faces[v_idx] = []
            vid_to_faces[v_idx].append(fc_idx)
    # each group is a ray in the lobe
    group_ids = here_df["Group_ID"].unique()
    ray_point_groups = []
    ray_angle_groups = []
    for group_id in group_ids:
        group_info = here_df[here_df["Group_ID"] == group_id]
        here_points = group_info.loc[:, ['X', 'Y', 'Z']].values.astype(np.float64)
        perpendicular_vs = []
        for point in here_points:
            # 1. find the closest face
            dist, index = shape_kdtree.query(point)
            closest_f_idx = vid_to_faces[index]
            closest_triplets = [shape.vertices.coords[shape.faces.vertex_ids[face_id]] for face_id in closest_f_idx]
            # sort by the distance between point and epicenter of the triangle, pick the closest one
            closest_triplet = sorted(closest_triplets, key=lambda x: np.linalg.norm(np.average(x, axis=0) - point))[0]
            perpendicular_vs.append(plane_standard_norm_vector(closest_triplet))
        # sample points
        spline_points = natural_resample(here_points, num_points=num_points)
        ray_point_groups.append(spline_points)
        # sample angles, used to guide local shape capture
        spline_angles = natural_resample(perpendicular_vs, num_points=num_points)
        ray_angle_groups.append(spline_angles)
    return ray_point_groups, ray_angle_groups  # TODO make a class


def gen_spline_points(
        here_df: pd.DataFrame,
        keys: Union[Tuple[str], List[str]] = ("_top", "_bottom"),
        num_points: int = 30) -> List[ArrayLike]:
    res_points = []
    for type_str in keys:
        here_rows = here_df[here_df["Type"].str.endswith(type_str)]
        here_points = np.array(here_rows.loc[:, ['X', 'Y', 'Z']].values, dtype=np.float64)
        here_spline = KochanekBartels(here_points)
        here_steps = np.linspace(0, here_spline.grid[-1], num_points)
        here_spline_points = np.array([here_spline.evaluate(_st) for _st in here_steps])
        res_points.append(here_spline_points)
    return res_points
    # plot_crano += k3d.points(top_spline_points, point_size=0.001)
    # plot_crano += k3d.line(top_spline_points, width=0.001)
    # plot_crano
    #
    # bottom_rows = top_bottom_df[top_bottom_df["Type"].str.endswith("_bottom")]
    # bottom_points = np.array(bottom_rows.loc[:, ['X', 'Y', 'Z']].values, dtype=np.float64)
    # bottom_spline = KochanekBartels(bottom_points)
    # bottom_steps = np.linspace(0, bottom_spline.grid[-1], num_ray_points)
    # bottom_spline_points = np.array([bottom_spline.evaluate(_st) for _st in bottom_steps])
    # plot_crano += k3d.points(bottom_spline_points, point_size=0.001)
    # plot_crano += k3d.line(bottom_spline_points, width=0.001)
    # plot_crano
    # return [top_spline_points, bottom_spline_points]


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

