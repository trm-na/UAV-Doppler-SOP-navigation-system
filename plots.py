import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.animation as animation

RESULTS_PATH = "../Results"

def plot_2D(tx_list, gt_path, est_path, title = "2D case study", save_ani = False):
    """
    Plots the 2D scenario according to the given transmitter locations and the path the UAV 
    will follow.

    Parameters
    ----------
        tx_list : list 
            List of the transmitters.
        gt_path : list
            List of coordinates that represent the path that the UAV will follow.
        est_path : list
            List of coordinates that represent the path that the algorithm estimates.
        title : string
            The title for the plot.
        save_ani : bool
                    True: saves an animation of the trajectory.
                    False: the animation is not generated.

    Returns
    -------
        ani : animation
            The animation of the UAV following the given path.
    """
    # Get the locations of the transmitters
    tx_locations = [tx.location for tx in tx_list]

    # Get maximum absolute value of the coordinates of the transmitters and the followed path and 
    # fix the axes according to the greatest one
    x_max_tx = max(np.abs(tx_locations), key = lambda sublist: sublist[0])[0]
    y_max_tx = max(np.abs(tx_locations), key = lambda sublist: sublist[1])[1]

    x_max_path = max(np.abs(gt_path), key = lambda sublist: sublist[0])[0]
    y_max_path = max(np.abs(gt_path), key = lambda sublist: sublist[1])[1]

    x_max = max(x_max_tx, x_max_path)
    y_max = max(y_max_tx, y_max_path)

    lim_max = max(x_max, y_max)

    # STATIC
    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    ax.set_xlim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    ax.set_ylim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))

    # Plot the transmitters
    tx_array = np.array(tx_locations)
    plt.plot(tx_array[:, 0], tx_array[:, 1], 'ro', label = "Transmitter")

    # Plot the UAV
    uav, = plt.plot(gt_path[-1][0], gt_path[-1][1], 'gx', markersize = 10.0, label = "UAV")

    # Plot the ground truth map
    gt_x, gt_y = zip(*gt_path)
    plt.plot(gt_x, gt_y, '-b', label = "Ground Truth")

    # Plot the estimated map
    est_x, est_y = zip(*est_path)
    plt.plot(est_x, est_y, '--k', label = "Estimation")

    # Set the labels
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(f"{title}")
    plt.legend()

    # Save figure as a png
    filename = title.replace(" ", "_")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))


    # ANIMATION
    if save_ani:
        # Create the figure
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111)
    
        ax.set_xlim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
        ax.set_ylim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    
        # Plot the transmitters
        tx_array = np.array(tx_locations)
        plt.plot(tx_array[:, 0], tx_array[:, 1], 'ro', label = "Transmitter")
    
        # Plot the UAV
        uav, = plt.plot(0, 0, 'gx', markersize = 10.0, label = "UAV")
        
        # Plot the ground truth map
        gt, = plt.plot(0, 0, '-b', label = "Ground Truth")

        # Plot the estimated map
        est, = plt.plot(0, 0, '--k', label = "Estimation")

        # Set the labels
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        plt.title(f"{title}")
        plt.legend()

        # Function to update the plot, moving the UAV to the next location and plotting the ground truth and 
        # estimated paths
        def update(frame):
            uav.set_data([gt_path[frame][0]], [gt_path[frame][1]])
            gt.set_data([gt_path[t][0] for t in range(frame + 1)], [gt_path[t][1] for t in range(frame + 1)])
            est.set_data([est_path[t][0] for t in range(frame + 1)], [est_path[t][1] for t in range(frame + 1)])
            return uav, gt, est

        # Create an animation using the update function and save it as a gif
        filename = title.replace(" ", "_")
        os.makedirs(RESULTS_PATH, exist_ok = True)
        ani = animation.FuncAnimation(fig, update, frames = len(gt_path), interval = 1000/60)
        ani.save(os.path.join(RESULTS_PATH, f"{filename}.gif"), fps = 60)
        return ani


def plot_3D(tx_list, gt_path, est_path, title = "3D case study", save_ani = False):
    """
    Plots the 3D scenario according to the given transmitter locations and the path the UAV 
    will follow.

    Parameters
    ----------
        tx_list : list
            List of the transmitters.
        gt_path : list
            List of coordinates that represent the path that the UAV will follow.
        est_path : list
            List of coordinates that represent the path that the algorithm estimates.
        title : string
            The title for the plot.
        save_ani : bool
            True: saves an animation of the trajectory.
            False: the animation is not generated.

    Returns
    -------
        ani : animation
            The animation of the UAV following the given path.
    """
    # Get the locations of the transmitters
    tx_locations = [tx.location for tx in tx_list]

    # Get maximum absolute value of the coordinates of the transmitters and the followed path and 
    # fix the axes according to the greatest one
    x_max_tx = max(np.abs(tx_locations), key = lambda sublist: sublist[0])[0]
    y_max_tx = max(np.abs(tx_locations), key = lambda sublist: sublist[1])[1]
    z_max_tx = max(np.abs(tx_locations), key = lambda sublist: sublist[2])[2]

    x_max_path = max(np.abs(gt_path), key = lambda sublist: sublist[0])[0]
    y_max_path = max(np.abs(gt_path), key = lambda sublist: sublist[1])[1]
    z_max_path = max(np.abs(gt_path), key = lambda sublist: sublist[2])[2]

    x_max = max(x_max_tx, x_max_path)
    y_max = max(y_max_tx, y_max_path)
    z_max = max(z_max_tx, z_max_path)

    lim_max = max(x_max, y_max)

    # STATIC
    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection = '3d')

    ax.set_xlim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    ax.set_ylim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    ax.set_zlim(0, np.ceil(z_max * 1.1))

    # Plot the transmitters
    tx_array = np.array(tx_locations)
    plt.plot(tx_array[:, 0], tx_array[:, 1], tx_array[:, 2], 'ro', label = "Transmitter")

    # Plot the UAV
    plt.plot(gt_path[-1][0], gt_path[-1][1], gt_path[-1][2], 'gx', markersize = 10.0, label = "UAV")

    # Plot the ground truth map
    gt_x, gt_y, gt_z = zip(*gt_path)
    plt.plot(gt_x, gt_y, gt_z, '-b', label = "Ground Truth")

    # Plot the estimated map
    est_x, est_y, est_z = zip(*est_path)
    plt.plot(est_x, est_y, est_z, '--k', label = "Estimation")

    # Set the labels
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    ax.set_zlabel("z (m)")
    plt.title(f"{title}")
    plt.legend()

    # Save figure as a png
    filename = title.replace(" ", "_").replace("$", "")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))


    # ANIMATION
    if save_ani:
        # Create the figure
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection = '3d')

        ax.set_xlim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
        ax.set_ylim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
        ax.set_zlim(0, np.ceil(z_max * 1.1))

        # Plot the transmitters
        tx_array = np.array(tx_locations)
        plt.plot(tx_array[:, 0], tx_array[:, 1], tx_array[:, 2], 'ro', label = "Transmitter")

        # Plot the UAV
        uav, = plt.plot(gt_path[0][0], gt_path[0][1], gt_path[0][2], 'gx', markersize = 10.0, label = "UAV")

        # Plot the ground truth map
        gt, = plt.plot(gt_path[0][0], gt_path[0][1], gt_path[0][2], '-b', label = "Ground Truth")

        # Plot the estimated map
        est, = plt.plot(est_path[0][0], est_path[0][1], est_path[0][2], '--k', label = "Estimation")

        # Set the labels
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        ax.set_zlabel("z (m)")
        plt.title(f"{title}")
        plt.legend()

        # Function to update the plot, moving the UAV to the next location and plotting the ground truth and 
        # estimated paths
        def update(frame):
            uav.set_data_3d([gt_path[frame][0]], [gt_path[frame][1]], [gt_path[frame][2]])
            gt.set_data_3d([gt_path[t][0] for t in range(frame + 1)], [gt_path[t][1] for t in range(frame + 1)], [gt_path[t][2] for t in range(frame + 1)])
            est.set_data_3d([est_path[t][0] for t in range(frame + 1)], [est_path[t][1] for t in range(frame + 1)], [est_path[t][2] for t in range(frame + 1)])
            return uav, gt, est

        # Create an animation using the update function and save it as a gif
        filename = title.replace(" ", "_").replace("$", "")
        os.makedirs(RESULTS_PATH, exist_ok = True)
        ani = animation.FuncAnimation(fig, update, frames = len(gt_path), interval = 1000/60)
        ani.save(os.path.join(RESULTS_PATH, f"{filename}.gif"), fps = 60)
        return ani


def plot_error_2d(real, estimated, title = "Error"):
    """
    Plots the 2D error according to the given real and estimated values for the followed paths.

    Parameters
    ----------
        real : list
            List of lists containing the coordinates of the ground truth path.
        estimated : list
            List of lists containing the coordinates of the estimated path.
        title : string
            The title for the plot.

    Returns
    -------
        error : list
            List containing all the error values.
    """
    # Compute error
    error = [((e[0] - r[0])**2 + (e[1] - r[1])**2)**0.5 for e, r in zip(estimated, real)]

    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    # Plot error
    plt.plot(error, label = "Error (Distance)")

    # Set the labels
    plt.xlabel("Time (s)")
    plt.ylabel("Error (m)")
    plt.title(f"{title}")
    plt.legend()

    filename = title.replace(" ", "_")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))

    plt.show()

    return error


def plot_error_3d(real, estimated, dt, title = "Error"):
    """
    Plots the 3D error according to the given real and estimated values for the followed paths.

    Parameters
    ----------
        real : list
            List of lists containing the coordinates of the ground truth path.
        estimated : list
            List of lists containing the coordinates of the estimated path.
        dt: float
            Elapsed time between position updates.
        title : string
            The title for the plot.

    Returns
    -------
        error : list
            List containing all the error values.
    """
    # Compute errors
    error = [((e[0] - r[0])**2 + (e[1] - r[1])**2 + (e[2] - r[2])**2)**0.5 for e, r in zip(estimated, real)]
    error_x = [np.abs((e[0] - r[0])) for e, r in zip(estimated, real)]
    error_y = [np.abs((e[1] - r[1])) for e, r in zip(estimated, real)]
    error_z = [np.abs((e[2] - r[2])) for e, r in zip(estimated, real)]

    # Get the time array
    t = np.arange(0, len(error) * dt, dt)

    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    # Plot errors
    plt.plot(t, error, label = "Error (Distance)")
    plt.plot(t, error_x, label = "Error (x)")
    plt.plot(t, error_y, label = "Error (y)")
    plt.plot(t, error_z, label = "Error (z)")

    # Set the labels
    plt.xlabel("Time (s)")
    plt.ylabel("Error (m)")
    plt.title(f"{title}")
    plt.legend()

    filename = title.replace(" ", "_").replace("$", "")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))

    plt.show()

    return error



def plot_tx_cal_3D(true_tx_list, est_tx_list, cal_path, title = "TX calibration"):
    """
    Plots the 3D scenario for the calibration according to the given transmitter locations and the 
    path the UAV has followed.

    Parameters
    ----------
        true_tx_list : list
            Transmitter list with the real data.
        est_tx_list : list
            Transmitter list with the estimated data.
        cal_path : list
            List of coordinates that represent the path that the UAV has followed.
        est_path : list
            List of coordinates that represent the path that the algorithm estimates.
        title : string
            The title for the plot.
    """
    # Get the locations of the transmitters, both the real and the estimade ones
    true_tx_locations = [tx.location for tx in true_tx_list]
    est_tx_locations = [tx.location for tx in est_tx_list]

    # Get maximum absolute value of the coordinates of the true and estimated transmitters
    # to fix the axes according to the greatest one
    x_max_true_tx = max(np.abs(true_tx_locations), key = lambda sublist: sublist[0])[0]
    y_max_true_tx = max(np.abs(true_tx_locations), key = lambda sublist: sublist[1])[1]
    z_max_true_tx = max(np.abs(true_tx_locations), key = lambda sublist: sublist[2])[2]

    x_max_est_tx = max(np.abs(est_tx_locations), key = lambda sublist: sublist[0])[0]
    y_max_est_tx = max(np.abs(est_tx_locations), key = lambda sublist: sublist[1])[1]
    z_max_est_tx = max(np.abs(est_tx_locations), key = lambda sublist: sublist[2])[2]

    x_max_path = max(np.abs(cal_path), key = lambda sublist: sublist[0])[0]
    y_max_path = max(np.abs(cal_path), key = lambda sublist: sublist[1])[1]
    z_max_path = max(np.abs(cal_path), key = lambda sublist: sublist[2])[2]

    x_max = max(x_max_true_tx, x_max_est_tx, x_max_path)
    y_max = max(y_max_true_tx, y_max_est_tx, y_max_path)
    z_max = max(z_max_true_tx, z_max_est_tx, z_max_path)

    lim_max = max(x_max, y_max)

    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection = '3d')

    ax.set_xlim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    ax.set_ylim(np.floor(-lim_max * 1.1), np.ceil(lim_max * 1.1))
    ax.set_zlim(0.0, np.ceil(z_max * 1.1))

    # Plot the transmitters
    tx_true_array = np.array(true_tx_locations)
    tx_est_array = np.array(est_tx_locations)
    plt.plot(tx_true_array[:, 0], tx_true_array[:, 1], tx_true_array[:, 2], 'ro', label = "Real transmitter")
    plt.plot(tx_est_array[:, 0], tx_est_array[:, 1], tx_est_array[:, 2], 'k^', label = "Estimated transmitter")

    # Plot a line connecting the estimated and real transmitters
    for true_pos, est_pos in zip(tx_true_array, tx_est_array):
        plt.plot([true_pos[0], est_pos[0]], [true_pos[1], est_pos[1]], [true_pos[2], est_pos[2]], 'g--')

    # Plot the UAV
    plt.plot(cal_path[-1][0], cal_path[-1][1], cal_path[-1][2], 'gx', markersize = 10.0, label = "UAV")

    # Plot the calibratio path
    gt_x, gt_y, gt_z = zip(*cal_path)
    plt.plot(gt_x, gt_y, gt_z, '-b', label = "Ground Truth")

    # Set the labels
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    ax.set_zlabel("z (m)")
    plt.title(f"{title}")
    plt.legend()

    # Save figure as a png
    filename = title.replace(" ", "_").replace("$", "")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))


def plot_error_3d_constant_vs_accelerated_v(real_const, estimated_const, real_acc, estimated_acc, dt, title = "Error"):
    """
    Plots the 3D error according to the given real and estimated values for the followed paths 
    comparing the constant and accelerated velocity cases.

    Parameters
    ----------
        real_const : list
            List of lists containing the coordinates of the ground truth path for the constant velocity case.
        estimated_const : list
            List of lists containing the coordinates of the estimated path for the constant velocity case.
        real_acc : list
            List of lists containing the coordinates of the ground truth path for the accelerated velocity case.
        estimated_acc : list
            List of lists containing the coordinates of the estimated path for the accelerated velocity case.
        dt: float
            Elapsed time between position updates.
        title : string
            The title for the plot.

    Returns
    -------
        error : list
            List containing all the error values.
    """
    # Compute errors
    error_const = [((e[0] - r[0])**2 + (e[1] - r[1])**2 + (e[2] - r[2])**2)**0.5 for e, r in zip(estimated_const, real_const)]

    error_acc = [((e[0] - r[0])**2 + (e[1] - r[1])**2 + (e[2] - r[2])**2)**0.5 for e, r in zip(estimated_acc, real_acc)]

    # Get the time array
    t = np.arange(0, len(error_const) * dt, dt)

    # Create the figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    # Plot errors
    plt.plot(t, error_const, label = "Error (Distance) - Constant velocity")

    plt.plot(t, error_acc, color = "purple", label = "Error (Distance) - Accelerated")

    # Set the labels
    plt.xlabel("Time (s)")
    plt.ylabel("Error (m)")
    plt.title(f"{title}")
    plt.legend()

    filename = title.replace(" ", "_")
    os.makedirs(RESULTS_PATH, exist_ok = True)
    plt.savefig(os.path.join(RESULTS_PATH, f"{filename}.png"))

    plt.show()

    return error_const, error_acc