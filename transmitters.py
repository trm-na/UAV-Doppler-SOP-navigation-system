import numpy as np
from dataclasses import dataclass


@dataclass
class Transmitter_2D:
    """
    Class to store all the information related to a transmitter in 2D.

    Properties
    ----------
        location : tuple
            Coordinates of the transmitter in 2D.
        frequency : float
            Transmission frequency in Hz.
        power : float
            Transmission power in dBm.
        gain : float
            Transmission gain in dBi.
    """
    location: tuple[float, float]
    frequency: float
    power: float
    gain: float


@dataclass
class Transmitter_3D:
    """
    Class to store all the information related to a transmitter in 3D.

    Properties
    ----------
        location : tuple
            Coordinates of the transmitter in 3D.
        frequency : float
            Transmission frequency in Hz.
        power : float
            Transmission power in dBm.
        gain : float
            Transmission gain in dBi.
    """
    location: tuple[float, float, float]
    frequency: float
    power: float
    gain: float


def random_tx_2d(xmin, xmax, ymin, ymax, fmin, fmax, pmin, pmax, gmin, gmax, N):
    """
    Creates N transmitters in random locations within the given boundaries.
    
    Parameters
    ----------
        xmin : float
            Minimum x value a transmitter can have.
        xmax : float
            Maximum x value a transmitter can have.
        ymin : float
            Minimum y value a transmitter can have.
        ymax : float
            Maximum y value a transmitter can have.
        fmin : float
            Minimum frequency value a transmitter can use.
        fmax : float
            Maximum frequency value a transmitter can use.
        pmin : float
            Minimum transmission power for a transmitter in dBm.
        pmax : float
            Maximum transmission power for a transmitter in dBm.
        gmin : float
            Minimum gain for a transmitter in dBi.
        gmax : float
            Maximum gain for a transmitter in dBi.
        N : int
            Number of transmitters to generate.

    Returns
    -------
       tx_list : list
            List of transmitters with their location and frequency.
    """
    # Generate the x coordinates
    x = np.random.uniform(xmin, xmax, N)

    # Generate the y coordinates
    y = np.random.uniform(ymin, ymax, N)

    # Generate the frequencies
    f = np.random.uniform(fmin, fmax, N)

    # Generate the transmission powers
    p = np.random.uniform(pmin, pmax, N)

    # Generate the antenna gains
    g = np.random.uniform(gmin, gmax, N)

    # Generate the transmitters' coordinates list
    location_list = [tuple(item) for item in zip(x, y)]

    # Generate the transmitter list
    tx_list = [Transmitter_2D(location, f[i], p[i], g[i]) for i, location in enumerate(location_list)]

    return tx_list


def random_tx_3d(xmin, xmax, ymin, ymax, zmin, zmax, fmin, fmax, pmin, pmax, gmin, gmax, N):
    """
    Creates N transmitters in random locations within the given boundaries.
    
    Parameters
    ----------
        xmin : float
            Minimum x value a transmitter can have.
        xmax : float
            Maximum x value a transmitter can have.
        ymin : float
            Minimum y value a transmitter can have.
        ymax : float
            Maximum y value a transmitter can have.
        zmin : float
            Minimum z value a transmitter can have.
        zmax : float
            Maximum z value a transmitter can have.
        fmin : float
            Minimum frequency value a transmitter can use.
        fmax : float
            Maximum frequency value a transmitter can use.
        pmin : float
            Minimum transmission power for a transmitter in dBm.
        pmax : float
            Maximum transmission power for a transmitter in dBm.
        gmin : float
            Minimum gain for a transmitter in dBi.
        gmax : float
            Maximum gain for a transmitter in dBi.
        N : int
            Number of transmitters to generate.

    Returns
    -------
       tx_list : list
            List of transmitters with their location and frequency.
    """
    # Generate the x coordinates
    x = np.random.uniform(xmin, xmax, N)

    # Generate the y coordinates
    y = np.random.uniform(ymin, ymax, N)

    # Generate the z coordinates
    if zmin < 0:
        zmin = 0
    z = np.random.uniform(zmin, zmax, N)

    # Generate the frequencies
    f = np.random.uniform(fmin, fmax, N)

    # Generate the transmission powers
    p = np.random.uniform(pmin, pmax, N)

    # Generate the antenna gains
    g = np.random.uniform(gmin, gmax, N)

    # Generate the transmitters' coordinates list
    location_list = [tuple(item) for item in zip(x, y, z)]

    # Generate the transmitter list
    tx_list = [Transmitter_3D(location, f[i], p[i], g[i]) for i, location in enumerate(location_list)]

    return tx_list