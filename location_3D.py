import numpy as np
from scipy.optimize import least_squares

C = 3e8
BAROMETER_NOISE_STD = 0.075  # m
IMU_NOISE_STD = 0.003  # m/s/sqrt(s)

def Doppler_frequency_3D(pos, tx_list, v, sigma_f = 1.0):
    """
    Computes the received frequency according to the Doppler shift for 3D data.
    
    Parameters
    ----------
        pos: tuple
            Coordinates of the UAV.
        tx_list: list
            List of the transmitters.
        v: tuple
            Velocity vector of the UAV. It is assumed that the UAV does not stop moving.
        sigma_f: float
            Standard deviation in Hz for the received frequency noise.
    
    Returns
    -------
        fr_list: list
            List of received frequencies from the transmitters.
    """
    fr_list = []

    # Get the velocity components
    vx, vy, vz = v

    for tx in tx_list:
        # Get the transmitter and UAV coordinates
        x_tx, y_tx, z_tx = tx.location
        x_uav, y_uav, z_uav = pos

        # Get the transmitter frequency
        fc = tx.frequency

        # Get the LOS vector from the UAV to the transmitter
        dx = x_tx - x_uav
        dy = y_tx - y_uav
        dz = z_tx - z_uav
        d = np.sqrt(dx**2 + dy**2 + dz**2)

        # Get the unit LOS vector
        ux = dx/d
        uy = dy/d
        uz = dz/d

        # Get the radial velocity (projection of the velocity onto the LOS vector)
        v_rad = vx * ux + vy * uy + vz * uz

        # Compute the received frequency, adding some noise
        fr = fc * (1 + v_rad/C) + np.random.normal(0.0, sigma_f)

        # Add the received frequency to the list
        fr_list.append(fr)

    return fr_list


def Doppler_shift_and_IMU_residuals(state, fr_list, tx_list, v_imu, h, prev_pos, dt, sigma_f = 1.0, sigma_v = 1.0, sigma_motion = 1.0, sigma_h = 1.0):
    """
    Computes the Doppler shift and IMU residuals for the Doppler measurements.

    Parameters
    ----------
        state: tuple
            Candidate coordinates and velocity of the UAV.
        fr_list: list
            fr_list[i] contains the received frequency associated with tx_list[i].
        tx_list: list
            List of transmitters.
        v_imu: tuple
            Velocity vector of the UAV. It is assumed that the UAV does not stop moving.
        h: float
            Height value obtained from the altimeter.
        prev_pos: tuple
            Coordinates of the UAV's most recent known position.
        dt: float
            Time that has passed from the last position update.
        sigma_f: float or list
            Standard deviation of the Doppler shift in hertzs.
        sigma_v: float or list
            Standard deviation of the IMU velocity in m/s.
        sigma_motion: float or list
            Standard deviation of the motion estimation in m.
        sigma_h: float
            Standard deviation of the height estimation in m.

    Returns
    -------
        residuals: array
            Doppler shift residuals.
    """
    # Get the state and the UAV's velocity vector and previous position as arrays
    state = np.asarray(state, dtype = float)

    pos = state[:3]
    v_est = state[3:]
    h_est = pos[2]

    prev_pos = np.asarray(prev_pos, dtype = float)
    v_imu = np.asarray(v_imu, dtype = float)

    # Create the array for the standard deviations according to the given parameters
    if np.isscalar(sigma_f):
        sigma_f_values = np.ones(len(tx_list)) * sigma_f
    else:
        sigma_f_values = np.asarray(sigma_f, dtype = float)

    if np.isscalar(sigma_v):
        sigma_v_values = np.ones(len(v_imu)) * sigma_v
    else:
        sigma_v_values = np.asarray(sigma_v, dtype = float)

    if np.isscalar(sigma_motion):
        sigma_motion_values = np.ones(len(prev_pos)) * sigma_motion
    else:
        sigma_motion_values = np.asarray(sigma_motion, dtype = float)

    # Avoid division by zero
    sigma_f_values = np.maximum(sigma_f_values, 1e-12)
    sigma_v_values = np.maximum(sigma_v_values, 1e-12)
    sigma_motion_values = np.maximum(sigma_motion_values, 1e-12)
    sigma_h_value = np.maximum(sigma_h, 1e-12)

    residuals = []

    # Get the Doppler shift residual for each transmitter
    for i, tx in enumerate(tx_list):
        # Get the transmitter location and the transmitted and received frequencies
        p_tx = np.asarray(tx.location, dtype = float)
        fc = tx.frequency
        fr = fr_list[i]

        # Compute the line of sight (LOS) vector and the distance between the candidate position and
        # the transmitter 
        los = p_tx - pos
        d = np.linalg.norm(los)

        # If the UAV is in the same position as the transmitter, apply a large penalty 
        # (avoids division by 0)
        if d <= 1e-9:
            residuals.append(1e6)
            continue

        # Get the unit vector for the LOS and project the UAV's velocity vector onto it to get 
        # the radial velocity
        u = los/d
        v_rad = np.dot(v_est, u)

        # Compute the estimated received frequency
        fr_est = fc * (1.0 + v_rad/C)

        # Compute the residual according to the received frequency and append it to the list
        residuals.append((fr - fr_est)/sigma_f_values[i])

    # Get the IMU residuals
    residuals.extend((v_est - v_imu)/sigma_v_values)

    # Get the motion residuals
    pos_est = prev_pos + v_est * dt
    residuals.extend((pos - pos_est)/sigma_motion_values)

    # Get the height residual
    residuals.append((h_est - h)/sigma_h_value)

    # Return both residuals concatenated
    return np.asarray(residuals)


def locate_doppler_imu_ls(fr_list, tx_list, prev_pos, v_imu, h, dt, sigma_f = 1.0, sigma_v = 1.0, sigma_motion = 1.0, sigma_h = 1.0, return_full = False):
    """
    Locates the UAV using the Doppler shift, the IMU velocity and nonlinear least squares using the 
    previous recorded position plus the displacement according to the IMU information as the initial 
    guess.
    
    Parameters
    ----------
        fr_list: list
            List of received frequencies from the transmitters.
        tx_list: list
            List of transmitters.
        prev_pos: tuple
            Coordinates of the UAV's most recent known position.
        v_imu: tuple
            Velocity vector of the UAV. It is assumed that the UAV does not stop moving.
        h: float
            Height value obtained from the altimeter.
        dt: float
            Time that has passed from the last position update.
        sigma_f: float
            Standard deviation of the received frequency in hertz.
        sigma_v: float or list
            Standard deviation of the IMU velocity in m/s.
        sigma_motion: float or list
            Standard deviation of the motion estimation in m.
        sigma_h: float
            Standard deviation of the height estimation in m.
        return_full: bool
            True: Returns estimated location and velocity vector.
            False: Returns estimated location.

    Returns
    -------
        location: tuple
            Estimated UAV position.
        velocity: tuple
            Estimated UAV velocity vector.
    """    
    # Get the previous position and the velocity as arrays
    prev_pos_arr = np.asarray(prev_pos, dtype = float)
    v_arr = np.asarray(v_imu, dtype = float)
            
    # Compute the initial guess as the previous UAV position plus the displacement (dead-reckoning)
    x0 = prev_pos_arr + v_arr * dt

    # Initial state
    state0 = np.concatenate([x0, v_imu])

    # Compute the location as the least square value according to the bearing angle residuals
    result = least_squares(Doppler_shift_and_IMU_residuals, x0 = state0, args = (fr_list, tx_list, v_imu, h, prev_pos, dt, sigma_f, sigma_v, sigma_motion, sigma_h), loss = "soft_l1", x_scale = "jac")

    # Get the estimated position and velocity
    pos_est = tuple(result.x[:3])
    v_est = tuple(result.x[3:])

    if return_full:
        # Return the estimated location and the velocity vector as two tuples
        return pos_est, v_est
    else:
        # Return the estimated location as a tuple
        return pos_est
    

def run_estimation(gt_path, tx_list, sigma_f = 1.0, sigma_v = 1.0, sigma_motion = 1.0, sigma_h = 1.0, dt = 0.2, incremental_error = False):
    """
    Runs one localisation estimation.

    Parameters
    ----------
        gt_path : list
            Ground truth UAV trajectory.
        tx_list : list
            Transmitter list.
        sigma_f: float or list
            Standard deviation of the Doppler shift in hertzs.
        sigma_v : float or list
            Standard deviation of the IMU velocity in m/s.
        sigma_motion : float or list
            Standard deviation of the motion in m.
        sigma_h : float
            Standard deviation of the height estimation in m.
        dt : float
            Elapsed time between position updates.
        incremental_error : bool
            True: The velocity error increases over time.
            False: The velocity error doesn't increase over time. 

    Returns
    -------
        est_path : list
            Estimated trajectory.
    """
    # As the launch point is known, add it to the estimated path as the first point
    est_path = [gt_path[0]]

    velocity_error = np.zeros(3)

    for id, point in enumerate(gt_path):
        # Ignore first point (UAV has not begun its trajectory)
        if id == 0:
            continue

        # True velocity
        vx = (gt_path[id][0] - gt_path[id - 1][0])/dt
        vy = (gt_path[id][1] - gt_path[id - 1][1])/dt
        vz = (gt_path[id][2] - gt_path[id - 1][2])/dt
        v_true = np.array([vx, vy, vz])

        # IMU velocity error
        if incremental_error:
            velocity_error += np.random.normal(0.0, IMU_NOISE_STD * np.sqrt(dt), size = 3)
        else:
            velocity_error = np.random.normal(0.0, 0.3, size = 3)
            
        v_imu = v_true + velocity_error

        # Doppler measurements
        fr_list = Doppler_frequency_3D(point, tx_list, v_true, sigma_f)

        # Previous estimate
        prev_est = est_path[-1]

        # Altimeter
        z_altimeter = (gt_path[id][2] + np.random.normal(0, BAROMETER_NOISE_STD))

        # Compute the estimation for the timestamp
        estimate = locate_doppler_imu_ls(fr_list, tx_list, prev_est, v_imu, z_altimeter, dt, sigma_f, sigma_v, sigma_motion, sigma_h)

        # Append the estimated point to the estimated path
        est_path.append(estimate)

    return est_path



def run_estimation_no_tx(gt_path, true_tx_list, est_tx_list, sigma_f = 1.0, sigma_v = 1.0, sigma_motion = 1.0, sigma_h = 1.0, dt = 0.2, incremental_error = False):
    """
    Runs one localisation estimation when the transmitters are unknown.

    Parameters
    ----------
        gt_path : list
            Ground truth UAV trajectory.
        true_tx_list : list
            Transmitter list with the real data.
        est_tx_list : list
            Transmitter list with the estimated data.
        sigma_f: float or list
            Standard deviation of the Doppler shift in hertzs.
        sigma_v : float or list
            Standard deviation of the IMU velocity in m/s.
        sigma_motion : float
            Standard deviation of the motion in m.
        sigma_h : float
            Standard deviation of the height estimation in m.
        dt : float
            Elapsed time between position updates.
        incremental_error : bool
            True: The velocity error increases over time.
            False: The velocity error doesn't increase over time. 

    Returns
    -------
        est_path : list
            Estimated trajectory.
    """
    # As the launch point is known, add it to the estimated path as the first point
    est_path = [gt_path[0]]

    velocity_error = np.zeros(3)

    for id, point in enumerate(gt_path):
        # Ignore first point (UAV has not begun its trajectory)
        if id == 0:
            continue

        # True velocity
        vx = (gt_path[id][0] - gt_path[id - 1][0])/dt
        vy = (gt_path[id][1] - gt_path[id - 1][1])/dt
        vz = (gt_path[id][2] - gt_path[id - 1][2])/dt
        v_true = np.array([vx, vy, vz])

        # IMU velocity error
        if incremental_error:
            velocity_error += np.random.normal(0.0, IMU_NOISE_STD * np.sqrt(dt), size = 3)
        else:
            velocity_error = np.random.normal(0.0, 0.3, size = 3)
            
        v_imu = v_true + velocity_error

        # Doppler measurements
        fr_list = Doppler_frequency_3D(point, true_tx_list, v_true, sigma_f)

        # Previous estimate
        prev_est = est_path[-1]

        # Altimeter
        z_altimeter = (gt_path[id][2] + np.random.normal(0, BAROMETER_NOISE_STD))

        # Compute the estimation for the timestamp
        estimate = locate_doppler_imu_ls(fr_list, est_tx_list, prev_est, v_imu, z_altimeter, dt, sigma_f, sigma_v, sigma_motion, sigma_h)

        # Append the estimated point to the estimated path
        est_path.append(estimate)

    return est_path