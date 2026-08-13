import numpy as np
import location_3D as loc
from transmitters import Transmitter_3D
from scipy.optimize import least_squares

C = 3e8
IMU_NOISE_STD = 0.003  # m/s/sqrt(s)


def Doppler_shift_TX_residuals(state, fr_list, fc, uav_positions, uav_velocities, sigma_f = 1.0):
    """
    Computes the Doppler shift residuals for the Doppler measurements for the transmitter calibration
    when the carrier frequency is known or has been previously estimated.

    Parameters
    ----------
        state: tuple
            Candidate coordinates of the transmitter.
        fr_list: float
            The measured frequencies for the transmitter's signal along the calibration path.
        fc: float
            Known/Estimated carrier frequency from the transmitter.
        uav_positions: list
            List of coordinates of the UAV's position along the calibration path.
        uav_velocities: List
            List of the velocity vector of the UAV along the calibration path. 
            It is assumed that the UAV does not stop moving.
        sigma_f: float
            Standard deviation of the Doppler shift in hertzs.

    Returns
    -------
        residuals: array
            Doppler shift residuals.
    """
    # Get the state (transmitter position) as an array
    tx_pos = np.asarray(state, dtype = float)

    # Avoid division by zero
    sigma_f_value = np.maximum(sigma_f, 1e-12)

    residuals = []

    # Get the Doppler shift residual for every calibration sample
    for sample_id, fr_measured in enumerate(fr_list):
        # Get the UAV's position and velocity
        uav_pos = np.asarray(uav_positions[sample_id], dtype = float)
        uav_vel = np.asarray(uav_velocities[sample_id], dtype = float)

        # Compute the line of sight (LOS) vector and the distance between the candidate position and
        # the UAV 
        los = tx_pos - uav_pos
        d = np.linalg.norm(los)

        # If the UAV is in the same position as the transmitter, apply a large penalty 
        # (avoids division by 0)
        if d <= 1e-9:
            residuals.append(1e6)
            continue

        # Get the unit vector for the LOS and project the UAV's velocity vector onto it to get 
        # the radial velocity
        u = los/d
        v_rad = np.dot(uav_vel, u)

        # Compute the estimated received frequency
        fr_est = fc * (1.0 + v_rad/C)

        # Compute the residual according to the received frequency and append it to the list
        residuals.append((fr_measured - fr_est)/sigma_f_value)

    # Return the residuals
    return np.asarray(residuals)


def locate_tx_doppler_ls(x0, lower_bounds, upper_bounds, fr_list, fc, uav_positions, uav_velocities, sigma_f = 1.0):
    """
    Locates a transmitter using the Doppler shift and nonlinear least squares when the carrier 
    frequency is known or has been previously estimated.
    
    Parameters
    ----------
        x0: tuple
            Initial guess for the transmitter's location.
        lower_bounds: list
            List containing the lower bounds for the transmitters.
        upper_bounds: list
            List containing the upper bounds for the transmitters.
        fr_list: list
            List of lists of the received frequencies from the transmitters.
        fc: float
            Known/Estimated carrier frequency from the transmitter.
        uav_positions: list
            List of coordinates of the UAV's position along the calibration path.
        uav_velocities: List
            List of the velocity vector of the UAV along the calibration path. 
            It is assumed that the UAV does not stop moving.
        sigma_f: float
            Standard deviation of the Doppler shift in hertzs.

    Returns
    -------
        location: tuple
            Estimated transmitter position.
    """    
    # Get the initial guess as an array
    x0 = np.asarray(x0, dtype = float)

    # Create the bounds as arrays
    lower_bounds = np.asarray(lower_bounds, dtype = float)
    upper_bounds = np.asarray(upper_bounds, dtype = float)

    # Compute the location as the least square value according to the bearing angle residuals
    result = least_squares(Doppler_shift_TX_residuals, x0 = x0, bounds=(lower_bounds, upper_bounds), args = (fr_list, fc, uav_positions, uav_velocities, sigma_f), loss = "soft_l1", x_scale = "jac")

    return tuple(result.x)


def get_info_calibration(cal_path, true_tx_list, dt, sigma_f = 1.0, incremental_error = False):
    """
    Simulates the calibration path to get the measured frequencies and the IMU's velocities.

    Parameters
    ----------
        cal_path : list
            Calibration path followed by the UAV.
        true_tx_list : list
            Transmitter list with the real data.
        dt : float
                Elapsed time between measurements in the calibration path.
        sigma_f: float
            Standard deviation of the Doppler shift in hertzs.
        incremental_error : bool
            True: The velocity error increases over time.
            False: The velocity error doesn't increase over time. 

    Returns
    -------
        fr_list: array
            Array of arrays of the received frequencies from the transmitters at each point of the calibration path.
        cal_path: list
            List with the coordinates at each point of the calibration path but the first one.
        v_imu: list
            List with the velocity vector components at each point of the calibration path but the first one.
    """
    cal_path = np.asarray(cal_path, dtype = float)
    v_imu = np.zeros_like(cal_path, dtype = float)
    fr_list = []
    velocity_error = np.zeros(3)

    # Get the measured frequency and IMU velocity at each ppoint from the path according to the 
    # time between samples
    for id, point in enumerate(cal_path):
        # Ignore first point (UAV has not begun its trajectory)
        if id == 0:
            continue
        
        # True velocity
        vx = (cal_path[id][0] - cal_path[id - 1][0])/dt
        vy = (cal_path[id][1] - cal_path[id - 1][1])/dt
        vz = (cal_path[id][2] - cal_path[id - 1][2])/dt
        v_true = np.array([vx, vy, vz])

        # IMU velocity error
        if incremental_error:
            velocity_error += np.random.normal(0.0, IMU_NOISE_STD * np.sqrt(dt), size = 3)
        else:
            velocity_error = np.random.normal(0.0, 0.3, size = 3)
            
        v_imu[id] = v_true + velocity_error

        # Doppler measurements
        fr_list.append(loc.Doppler_frequency_3D(point, true_tx_list, v_true, sigma_f))

    # Get the received frequency list as a (NTX, NCALPOINTS) array
    fr_list = np.transpose(np.asarray(fr_list, dtype = float))

    return fr_list, cal_path[1:], v_imu[1:]


def run_calibration(tx_initial_guesses, lower_bounds, upper_bounds, fr_list, uav_positions, uav_velocities, sigma_f = 1.0):
    """
    Runs the estimation for the locations of teh transmitters.

    Parameters
    ----------
        tx_initial_guesses: list
            List of transmitters with the initial guesses.
        lower_bounds: list
            List containing the lower bounds for the transmitters.
        upper_bounds: list
            List containing the upper bounds for the transmitters.
        fr_list: list
            List of lists of the received frequencies from the transmitters.
        uav_positions: list
            List of coordinates of the UAV's position along the calibration path.
        uav_velocities: List
            List of the velocity vector of the UAV along the calibration path. 
            It is assumed that the UAV does not stop moving.

    Returns
    -------
        est_tx_list : list
            Transmitter list with the estimated data.
    """
    tx_list = []

    # Estimate each transmitter separatedly
    for i, tx in enumerate(tx_initial_guesses):
        # Get the initial guess for the transmitter location
        guess_tx_pos = np.asarray(tx.location, dtype = float)

        # Get the estimated transmitter position and central frequency
        tx_pos = locate_tx_doppler_ls(guess_tx_pos, lower_bounds, upper_bounds, fr_list[i, :], tx.frequency, uav_positions, uav_velocities, sigma_f)

        # Add the estimated transmitter to the list
        tx_list.append(Transmitter_3D(location = tx_pos, frequency = tx.frequency, power = tx.power, gain = tx.gain))

    return tx_list


def estimate_fc(true_tx_list, T, dt, sigma_f = 1.0, incremental_error = False):
    """
    Simulates the calibration path to get the measured frequencies and the IMU's velocities.

    Parameters
    ----------
        true_tx_list : list
            Transmitter list with the real data.
        T : float
            Carrier frequency estimation time in seconds.
        dt : float
            Elapsed time between frequency measurements.
        sigma_f: float
            Standard deviation of the Doppler shift in hertzs.
        incremental_error : bool
            True: The velocity error increases over time.
            False: The velocity error doesn't increase over time. 

    Returns
    -------
        fc_list: list
            List with the estimated carrier frequencies of the transmitters in the same order as
            true_tx_list.
    """
    # Get the number of points to create
    N = round(T/dt)

    # Create a "path"
    cal_path = np.zeros((N, 3))

    # Get the received frequencies according to the sample period
    fr_list = get_info_calibration(cal_path, true_tx_list, dt, sigma_f, incremental_error)[0]

    # Estimate the carrier frequency for each transmitter
    fc_list = []
    for i in range(len(fr_list)):
        fc_list.append(np.mean(fr_list[i]))

    return fc_list
