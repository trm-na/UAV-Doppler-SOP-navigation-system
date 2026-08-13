import numpy as np

C = 3e8


def pseudorange_RSSI(Pt, Pr, Gt, Gr, f):
    """
    Gets the pseudorange from the UAV to a transmitter according to the received signal strength.
    
    Parameters
    ----------
        Pt : float
            Transmitted power in dB.
        Pr : float
            Received power in dB.
        Gt : float
            Transmitter antenna gain in dBi.
        Gr : float
            Receiver antenna gain in dBi.
        f : float
            Original signal frequency.
    
    Returns
    -------
        pseudorange : float
            The pseudorange from the UAV to the transmitter according to the RSSI.
    """
    # Compute the wavelength
    l = C/f

    # Compute the free-space path loss
    Lf = Pt + Gt + Gr - Pr

    # Compute the pseudorange
    d = l/(4.0 * np.pi) * 10.0 ** (Lf/20.0)

    return d


def pseudorange_TOA(Tt, Tr):
    """
    Gets the pseudorange from the UAV to a transmitter according to the time the signal is 
    transmitted and received.
    
    Parameters
    ----------
        Tt : float
            Time when the signal was transmitted.
        Tr : float
            Time when the signal was received.
    
    Returns
    -------
        pseudorange : float
            The pseudorange from the UAV to the transmitter according to the TOA.
    """
    # Compute the pseudorange
    d = C * (Tr - Tt)

    return d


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