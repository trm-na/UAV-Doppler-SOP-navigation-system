import math
import numpy as np

C = 3e8

def angle_Doppler(fc, fr, v):
    """
    Gets the bearing angle from a transmitter to the UAV according to the original frequency of the 
    signal, the received freqency and the speed of the UAV.
    
    Parameters
    ----------
        fc : float
            Original frequency of the carrier.
        fr : float
            Received frequency with the Doppler effect.
        v : float
            Modulus of the speed of the UAV.
    
    Returns
    -------
        theta : float
            Bearing angle from the transmitter to the UAV according to the Doppler effect.
    """
    # Compute the Doppler shift
    fd = fr - fc
    argument = fd * C/(fc * v)

    # Noise protection
    argument = np.clip(argument, -1.0, 1.0)

    # Compute the bearing angle
    theta = np.arccos(argument)

    return theta


def Doppler_bearing_angles(pos, tx_list, v, sigma_f = 10.0):
    """
    Computes the bearing angles according to the Doppler shift.
    
    Parameters
    ----------
        pos: tuple
            Coordinates of the UAV.
        tx_list : list
            List of the transmitters.
        v : tuple
            Velocity vector of the UAV. It is assumed that the UAV does not stop moving.
        sigma_f: float
            Standard deviation in Hz for the received frequency noise.
    
    Returns
    -------
        angle_list: list
            List of bearing angles from the transmitters to the UAV.
    """
    angle_list = []

    # Get the velocity components
    vx, vy = v

    # Get the modulus of the velocity vector
    v_mod = np.sqrt(vx**2 + vy**2)

    # Get the UAV's direction
    phi = np.arctan2(vy, vx)

    for tx in tx_list:
        # Get the transmitter and UAV coordinates
        x_tx, y_tx = tx.location
        x_uav, y_uav = pos

        # Get the transmitter frequency
        fc = tx.frequency

        # Get the LOS vector from the transmitter to the UAV
        dx = x_uav - x_tx
        dy = y_uav - y_tx
        d = np.sqrt(dx**2 + dy**2)

        # Get the unit LOS vector
        ux = dx/d
        uy = dy/d

        # Get the radial velocity (projection of the velocity onto the LOS vector)
        v_rad = vx * ux + vy * uy

        # Compute the received frequency, adding some noise
        fr = fc * (1 + v_rad/C) + np.random.normal(0.0, sigma_f)

        # Compute the angle between the velocity and LOS vectors
        alpha = angle_Doppler(fc, fr, v_mod)

        # Add the bearing angles to the list
        angle_list.append([phi + alpha, phi - alpha])

    return angle_list


def ray_intersection(P1, theta1, P2, theta2):
    """
    Computes the intersection points of two rays given a point and a bearing angle for each ray. 
    If the rays are parallel or colinear, or if the rays do not intersect in the forward direction, 
    returns None. This code is based on the expression described in https://paulbourke.net/geometry/pointlineplane/.
    
    Parameters
    ----------
        P1: tuple
            x, y coordinates of point 1.
        theta1 : float
            Bearing angle in radians of line 1.
        P2: tuple
            x, y coordinates of point 2.
        theta2 : float
            Bearing angle in radians of line 2.
    
    Returns
    -------
        intersection : tuple
            Coordinates that represent the intersection points of both circles.
    """
    # Obtain the direction vector for both lines
    d1 = (np.cos(theta1), np.sin(theta1))
    d2 = (np.cos(theta2), np.sin(theta2))

    # Compute the intersection point between the rays
    r = (P2[0] - P1[0], P2[1] - P1[1])
    denom = float(np.cross(d1, d2))

    # If the rays are parallel or collinear, return None
    if np.isclose(denom, 0.0):
        return None
    else:
        t = float(np.cross(r, d2))/denom
        u = float(np.cross(r, d1))/denom

        # The intersection must lie in the forward direction of both bearings
        if t < 0 or u < 0:
            return None
        else:
            return (P1[0] + t * d1[0], P1[1] + t * d1[1])


def get_intersections_angles(angle_list, tx_list):
    """
    Gets a list of the possible positions of the UAV with a given bearing angle list and their 
    respective transmitter locations. There must be more than one transmitter in the list.
    
    Parameters
    ----------
        angle_list: list
            List of bearing angles from the transmitters to the UAV.
        tx_list : list
            List of transmitters. The position of each transmitter in this list must coincide with 
            the position of its respective bearing angle in the previous list.
    
    Returns
    -------
        intersection_list : list
            List of coordinates that represent the possible positions of the UAV.
    """
    # Create a list to store all the two-to-two valid ray intersections between the transmitters
    intersection_list = []

    # Get all the two-to-two valid ray intersections
    for tx_id, tx in enumerate(tx_list):
        if tx_id == (len(tx_list) - 1):
            break
        # Get the coordinates of the main transmitter
        x1, y1 = tx.location
        for theta1 in angle_list[tx_id]:
            for id in range(tx_id + 1, len(tx_list)):
                # Get the coordinates of the secondary transmitter
                tx2 = tx_list[id]
                x2, y2 = tx2.location
                for theta2 in angle_list[id]:
                    # Compute the possible intersection point
                    intersection = ray_intersection((x1, y1), theta1, (x2, y2), theta2)

                    # Append the point only if the returned value is not null
                    if intersection is not None:
                        intersection_list.append(intersection)

    # Return the list with all the possible UAV locations
    return intersection_list


def get_intersections_1_tx_angle(theta_list, tx_loc, prev_pos):
    """
    Gets the possible locations of the UAV when there is only one available transmitter according to
    the latter's location, its associated bearing angles and the UAV's most recent known position.
    This code follows https://math.stackexchange.com/questions/2598811/calculate-the-point-closest-to-multiple-rays.
    
    Parameters
    ----------
        theta : list
            Pair of angles in radians from the transmitter to the UAV.
        tx_loc : tuple
            List containing the coordinates of the transmitter.
        prev_pos : tuple
            Coordinates of the UAV's most recent known position.
    
    Returns
    -------
        intersection_list : list
            List of coordinates that represent the possible positions of the UAV.
    """
    # Get the transmitter and UAV coordinates
    x_tx = tx_loc[0]
    y_tx = tx_loc[1]
    x_uav = prev_pos[0]
    y_uav = prev_pos[1]

    intersection_list = []

    for theta in theta_list:
        # Get the ray direction vector
        d = (np.cos(theta), np.sin(theta))

        # Get the vector from the transmitter to the UAV
        vec = (x_uav - x_tx, y_uav - y_tx)

        # Proyect the vector onto the direction vector of the ray
        t = np.dot(vec, d)

        # Clamp the projection to ensure that the point doesn't fall behind the ray's start
        t = max(0.0, t)

        # Compute the new location coordinates
        x = x_tx + t * d[0]
        y = y_tx + t * d[1]
        intersection_list.append((x, y))

    return intersection_list


def get_location(intersection_list, prev_pos, n_tx):
    """
    Gets the location of the UAV given a list of possible locations. 
    This list should include more than two points.
    
    Parameters
    ----------
        intersection_list : list
            List of coordinates that represent the possible positions of the UAV.
        prev_pos : tuple
            Coordinates of the UAV's most recent known position.
        n_tx: int
            Number of transmitters.
    
    Returns
    -------
        location : list
            List that contains the current position of the UAV.
    """
    # Get the previous position coordinates
    prev_pos_arr = np.asarray(prev_pos, dtype = float)

    # Create a list to store the intersection points closest to the previous position
    close_intersections = []

    # Get the closest intersections to the previous position
    if len(intersection_list) > 0:
        intersections = np.asarray(intersection_list, dtype = float)

        # Remove NaN/Inf if any appear
        valid = np.all(np.isfinite(intersections), axis = 1)
        intersections = intersections[valid]

        if len(intersections) > 0:
            # Compute the distances to the previous position
            distances = np.linalg.norm(intersections - prev_pos_arr, axis = 1)
            sorted_indices = np.argsort(distances)

            # Get the closest intersections
            if n_tx == 1:
                n_valid_intersections = 1
            else:
                n_valid_intersections = math.comb(n_tx, 2)
            for idx in sorted_indices[:n_valid_intersections]:
                close_intersections.append(intersections[idx])
        
    # Compute the centre of mass of the closest intersections
    location = np.mean(close_intersections, axis = 0)

    # Return the estimated location as a tuple
    return tuple(location)


def get_location_2_tx(intersection_list, prev_pos):
    """
    Gets the location of the UAV when there are only two available transmitters according to their 
    respective intersection points and the UAV's most recent known position.
    
    Parameters
    ----------
        intersection_list : list
            List of coordinates that represent the possible positions of the UAV.
        prev_pos : tuple
            Coordinates of the UAV's most recent known position.
    
    Returns
    -------
        location : tuple
            List that contains the current position of the UAV.
    """
    # Get the intersections and UAV coordinates
    x_1 = intersection_list[0][0]
    y_1 = intersection_list[0][1]
    x_2 = intersection_list[1][0]
    y_2 = intersection_list[1][1]
    x_uav = prev_pos[0]
    y_uav = prev_pos[1]

    # Get the distances from the UAV's previous position to the intersection points
    d1 = np.sqrt((x_uav - x_1)**2 + (y_uav - y_1)**2)
    d2 = np.sqrt((x_uav - x_2)**2 + (y_uav - y_2)**2)

    # Return the closest intersection point as the new location
    if d1 < d2:
        return intersection_list[0]
    else:
        return intersection_list[1]


def locate_2d_angles(angle_list, tx_list, prev_pos):
    """
    Locates the UAV given a list of angles, the locations of the transmitters and the previous known
    position of the UAV.
    
    Parameters
    ----------
        angles_list: list
            List of angles from the transmitters to the UAV.
        tx_list : list
            List of the transmitters. The position of each transmitter in this list must coincide 
            with the position of its respective pseudorange in the previous list.
        prev_pos : tuple
            Coordinates of the UAV's most recent known position.
    
    Returns
    -------
        location : tuple
            Current position of the UAV.
    """
    # Return the previous position if there are no available transmitters
    if len(tx_list) < 1:
        return prev_pos
    
    # Get the possible positions of the UAV
    elif len(tx_list) == 1:
        intersection_list = get_intersections_1_tx_angle(angle_list[0], tx_list[0].location, prev_pos)
    else:
        intersection_list = get_intersections_angles(angle_list, tx_list)

    # If there are no intersections, return the previous position
    if len(intersection_list) == 0:
        return prev_pos
    
    # If there is only one intersection, return it as the location
    elif len(intersection_list) == 1:
        return intersection_list[0]
        
    # If there are only two possible locations, return the nearest one to the previous location
    elif len(intersection_list) == 2:
        return get_location_2_tx(intersection_list, prev_pos)
    
    # If there are more than two possible locations, return the one nearest to the previous position
    else:
        return get_location(intersection_list, prev_pos, len(tx_list))