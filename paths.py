import numpy as np

def line_2d(xend, yend, N):
    """
    Creates a line with N points from (0, 0) to the given final point.
    
    Parameters
    ----------
        xend : float
            x coordinate of the final point.
        yend : float
            y coordinate of the final point.
        N : int
            Number of points to generate.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Generate the time samples list
    time = np.linspace(0, 1, N)
    
    # Generate the coordinates of the path
    x = [xend * t for t in time]
    y = [yend * t for t in time]

    # Generate the path
    path = [tuple(item) for item in zip(x, y)]

    return path


def circle_2d(radius, N):
    """
    Creates a circle with N points and the given radius from (0, 0).
    
    Parameters
    ----------
        radius : float
            Radius of the circle.
        N : int
            Number of points to generate.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Generate the time samples list
    time = np.linspace(-np.pi/2, 3 * np.pi/2, N)

    # Generate the coordinates of the path
    x = [radius * np.cos(t) for t in time]
    y = [radius + radius * np.sin(t) for t in time]

    # Generate the path
    path = [tuple(item) for item in zip(x, y)]

    return path


def line_3d(zini, direction, v, T, dt):
    """
    Creates a line from (0, 0, zini) in the given direction with the given velocity for the given 
    flight time.
    
    Parameters
    ----------
        zini : float
            z coordinate of the starting point.
        direction : list
            Direction vector for the line.
        v : float
            Modulus of the velocity vector.
        T : float
            Flight time in seconds.
        dt: float
            Elapsed time from the last position update.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Get the unit vector for the direction
    direction = np.asarray(direction, dtype = float)
    u_dir = direction/np.linalg.norm(direction)

    # Create the initial position array
    pos = np.zeros(3)
    pos[2] = zini

    # Generate the time samples list
    time = np.arange(0, T, dt)
    time = np.append(time, T)

    # Generate the coordinates of the path
    path = [tuple(pos + v * u_dir * t) for t in time]

    return path


def circle_3d(zini, tilt, v, T, dt):
    """
    Creates a circle from (0, 0, zini) with the given tilt angle according to the given velocity 
    for the given flight time.
    
    Parameters
    ----------
        zini : float
            z coordinate of the starting point.
        tilt : float
            Tilt angle in radians.
        v : float
            Modulus of the velocity vector.
        T : float
            Flight time in seconds.
        dt: float
            Elapsed time from the last position update.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Get the number of points to create
    N = round(T/dt)

    # Compute the radius
    radius = (v * T)/(2 * np.pi)

    # Generate the time samples list
    time = np.linspace(-np.pi/2, 3 * np.pi/2, N, endpoint = False)

    # Generate the coordinates of the path
    x = radius * np.cos(time)
    y = radius * (1 + np.sin(time)) * np.cos(tilt)
    z = zini + radius * (1 + np.sin(time)) * np.sin(tilt)

    # Generate the path
    path = [tuple(item) for item in zip(x, y, z)]

    return path


def accelerated_line_3d(zini, direction, v0, vend, T, dt):
    """
    Creates a line from (0, 0, zini) in the given direction for the given flight time with a 
    constant acceleration according to the given initial and final speeds.
    
    Parameters
    ----------
        zini : float
            z coordinate of the starting point.
        direction : list
            Direction vector for the line.
        v0 : float
            Initial velocity modulus.
        vend : float
            Final velocity modulus.
        T : float
            Flight time in seconds.
        dt: float
            Elapsed time from the last position update.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Get the unit vector for the direction
    direction = np.asarray(direction, dtype = float)
    u_dir = direction/np.linalg.norm(direction)

    # Compute the acceleration
    a = (vend - v0)/T

    # Create the initial position array
    pos = np.zeros(3)
    pos[2] = zini

    # Generate the time samples list
    time = np.arange(0, T, dt)
    time = np.append(time, T)

    # Generate the coordinates of the path
    path = [tuple(pos + (v0 * t + 0.5 * a * t**2) * u_dir) for t in time]

    return path


def accelerated_circle_3d(zini, tilt, v0, vend, T, dt):
    """
    Creates a circle from (0, 0, zini) with the given tilt angle for the given flight time with a 
    constant acceleration according to the given initial and final speeds.
    
    Parameters
    ----------
        zini : float
            z coordinate of the starting point.
        tilt : float
            Tilt angle in radians.
        v0 : float
            Initial velocity modulus.
        vend : float
            Final velocity modulus.
        T : float
            Flight time in seconds.
        dt: float
            Elapsed time from the last position update.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Compute the acceleration
    a = (vend - v0)/T

    # Compute the radius
    radius = (v0 * T + 0.5 * a * T**2)/(2 * np.pi)

    # Generate the time and angles samples list
    time = np.arange(0, T, dt)
    theta = (v0 * time + 0.5 * a * time**2)/radius - np.pi/2

    # Generate the coordinates of the path
    x = radius * np.cos(theta) * np.cos(tilt)
    y = radius + radius * np.sin(theta)
    z = zini + radius * np.cos(theta) * np.sin(tilt)

    # Generate the path
    path = [tuple(item) for item in zip(x, y, z)]

    return path



def circle_3d_sinusoidal(zini, tilt, v, T, dt):
    """
    Creates a circle from (0, 0, zini) with the given tilt angle according to the given velocity 
    for the given flight time. In addition, the z component has a sinusoidal variation of up to 5 
    meters, completing 10 cycles along the complete trajectory.
    
    Parameters
    ----------
        zini : float
            z coordinate of the starting point.
        tilt : float
            Tilt angle in radians.
        v : float
            Modulus of the velocity vector.
        T : float
            Flight time in seconds.
        dt: float
            Elapsed time from the last position update.
    
    Returns
    -------
        path : list
            List of coordinates that represent the path that the UAV will follow.
    """
    # Get the number of points to create
    N = round(T/dt)

    # Compute the radius
    radius = (v * T)/(2 * np.pi)

    # Generate the time samples list
    time = np.linspace(-np.pi/2, 3 * np.pi/2, N, endpoint = False)

    # Generate the sinusoidal variation for the height if zini > 5 m
    if zini > 10:
        amp_var = 5
    elif zini < 5:
        amp_var = 0
    else:
        amp_var = zini - 5

    # Generate the coordinates of the path
    x = radius * np.cos(time)
    y = radius * (1 + np.sin(time)) * np.cos(tilt)
    z = zini + radius * (1 + np.sin(time)) * np.sin(tilt) + amp_var * np.sin(10 * (time + np.pi/2))

    # Generate the path
    path = [tuple(item) for item in zip(x, y, z)]

    return path