from collections.abc import Sequence
from numbers import Integral, Real
import numpy as np
import matplotlib.animation as animation
import matplotlib.pyplot as plt

DEF_A = 0.1 # default standing wave amplitude [m]
DEF_C = 1 # default speed parameter [m/s]
DEF_L = 1 # default string length [m]


# standing waves on a string

def standing_wave_1d(n, x, t, A=DEF_A, c=DEF_C, L=DEF_L):
    '''Calculate y(x,t) for a standing wave on a string.
    inputs:  n:  standing wave index.
             x:  x-position, or array of x-positions.
             t:  time.
             [A]:  amplitude of oscillation.
             [c]:  speed parameter.
             [L]:  length of string.
    output:  returns y(x,t) where this is either a single number (if
             x is) or an array.  Physical units are not checked so
             the user must be consistent.
    errors:  none.'''

    y = A * np.cos(n * np.pi * c * t / L) * np.sin(n * np.pi * x / L)
    return y


def make_anim_1d(x_arr, y_arrs, A=DEF_A, L=DEF_L, labels=None, t_arr=None):
    '''Create an animation from string data.
    inputs:  x_arr:  1d array of x-values.
             y_arrs:  either a 2d array of y-values, or a list/tuple of
               of 2d arrays.  In the array(s), the first index should
               correspond to timestep, and the second to the equivalent
               index in x_arr.
             [A]:  amplitude of oscillation.
             [L]:  length of string.
             [labels]:  a string, or a list/tuple of strings, to put in
               the plot legend.  Should correspond in order to the
               arrays in y_arrs.  If None, no legend is shown.
             [t_arr]:  array of time values; if passed, time will be
               shown in the animation.
    output:  uses the data to create and return a Matplotlib function
             animation object.
    errors:  TypeError if y_arrs and/or labels are of the wrong type,
             ValueError if labels is specified but is not equal in
             length to y_arrs.'''

    # check for correct y_arrs and labels types and values
    if isinstance(y_arrs, np.ndarray):
        strings = [y_arrs]
    elif isinstance(y_arrs, Sequence):
        for y_arr in y_arrs:
            if not isinstance(y_arr, np.ndarray):
                raise TypeError("all elements of y_arrs must be NumPy arrays")
        strings = y_arrs
    else:
        raise TypeError("y_arrs must be either a NumPy array or a list/tuple"
                        " of NumPy arrays")
    if isinstance(labels, str):
        string_labels = [labels]
    elif isinstance(labels, Sequence):
        for string_label in labels:
            if not isinstance(string_label, str):
                raise TypeError("all elements of string_labels must be strings")
        string_labels = labels            
    elif labels is not None:
        raise TypeError("labels must be either a string or a list/tuple"
                        " of strings")
    if labels is not None and len(strings) != len(string_labels):
        raise ValueError("length of lables not equal to length of y_arrs")
    # create the initial frame of the figure
    fig, ax = plt.subplots()
    N_s = len(strings)
    y_curr = [None] * N_s
    for k in range(N_s):
        y_curr[k] = ax.plot(x_arr, strings[k][0, :], label=string_labels[k])[0]
    ax.set(xlim=(0, L), ylim=(-A, A), xlabel=r"$x$ [m]", ylabel=r"$y$ [m]")
    plt.axhline(y=0, c='black')
    n_frames = len(strings[0])
    if t_arr is not None:
        plt.title(rf"$t$={t_arr[0]:g} s", loc='left')
    if labels is not None:
        plt.legend(loc='upper right')
    # the animation-generation routine requires an updating function.
    # we specify it here *inside* the body of the make_anim_1d()
    # function, because otherwise we'd have to pass a bunch of other
    # variables like y_curr and t_arr.  when you specify one function
    # inside another, it has access to all the local variables specfied
    # in the outer function, but cannot be accessed from outside that
    # function.
    # more information on Matplotlib animations can be found in the
    # official documentation:
    # https://matplotlib.org/stable/api/animation_api.html
    def update(j):
        for k in range(N_s):
            y_curr[k].set_ydata(strings[k][j, :])
        if t_arr is not None:
            plt.title(rf"$t$={t_arr[j]:g} s", loc='left')
        return y_curr
    ani = animation.FuncAnimation(fig=fig, func=update, frames=n_frames,
                                  interval=30)
    return ani


def standing_wave_1d_anim(n_vals, A=DEF_A, c=DEF_C, L=DEF_L, anim_dest='screen',
                          anim_file=None):
    '''Generate data for the motion of standing wave(s) on a string,
    and create an animation that is either displayed or saved as a GIF.
    inputs:  n_val:  an integer, or list/tuple of integers, for the
               index(es) of the standing wave(s).
             [A]:  amplitude of oscillation.
             [c]:  speed parameter.
             [L]:  length of string.
             [anim_dest]:  'screen' to display the animation on the
               screen, 'save' to save it to a file.  In the latter
               case, anim_file must be passed too.
             [anim_file]:  file name to save the animation to as a GIF,
               if anim_dist is 'save'.  The file name must end with the
               '.gif' extension.  No effect if anim_dest is 'screen'.
    output:  generates data for standing wave(s) of the specified
             index(es) in n_vals over one full period of the n=1
             standing wave (higher n values will have shorter periods),
             and an animation.  If more than one n-value was specified
             in n_vals, all of the standing waves are shown on the same
             plot.  If anim_dest is 'screen', the animation is played
             on the screen; if it is 'save', the animation is saved as
             a GIF with the file name in anim_file.
    errors:  TypeError if n_vals is not an integer or list/tuple of
             integers, or if anim_file is required but is not a string
             ValueError for invalid choice of anim_dest, or if
             anim_file is required but does not end in '.gif'.'''

    if isinstance(n_vals, Integral):
        n = [n_vals]
    elif isinstance(n_vals, Sequence):
        for n_val in n_vals:
            if not isinstance(n_val, Integral):
                raise TypeError("n_vals must be an integer or list/tuple of "
                                "integers")
        n = n_vals
    else:
        raise TypeError("n_vals must be an integer or list/tuple of integers")
    T = 2 * L / (1 * c) # period of n=1 standing wave
    x_arr = np.linspace(0, L, num=1001)
    t_arr = np.linspace(0, T, num=101)
    N_s = len(n)
    y_arrs = [None] * N_s
    labels = [None] * N_s
    for k in range(N_s):
        y_arrs[k] = np.zeros((len(t_arr), len(x_arr)))
        for j in range(len(t_arr)):
            y_arrs[k][j, :] = standing_wave_1d(n[k], x_arr, t_arr[j], A=A, c=c,
                                               L=L)
        labels[k] = rf"$n$={n[k]}"
    ani = make_anim_1d(x_arr, y_arrs, A=A, L=L, labels=labels, t_arr=t_arr)
    match anim_dest:
        case 'screen':
            plt.show()
        case 'save':
            if not isinstance(anim_file, str):
                raise TypeError("animation file name must be a string")
            if anim_file.split('.')[-1].lower() != 'gif':
                raise ValueError("animation file name must end in '.gif'")
            ani.save(anim_file)
        case _:
            raise ValueError("invalid choice for anim_dest")


# standing waves on a membrane

def standing_wave_2d(nx, ny, x, y, t, A=DEF_A, c=DEF_C, Lx=DEF_L, Ly=DEF_L):
    '''Calculate y(x,t) for a standing wave on a rectangular membrane.
    inputs:  nx, ny:  standing wave indexes.
             x:  x-position, or array of x-positions.
             y:  y-position, or array of y-positions.
             t:  time.
             [A]:  amplitude of oscillation.
             [c]:  speed parameter.
             [Lx]:  length of membrane in x-direction.
             [Ly]:  length of membrane in y-direction.
    output:  returns z(x,y,t) where this is either a single number (if
             both x and y are) or an array.  Physical units are not
             checked so the user must be consistent.  If one of x or
             y is a scalar and the other is a (1d) array, z is also
             returned as a 1d array.  If both x and y are 1d arrays,
             z is returned as a 2d array, with the rows corresponding
             to y and columns to x.
    errors:  none.'''

    knx = nx * np.pi / Lx
    kny = ny * np.pi / Ly
    wnxny = c * np.pi * np.sqrt((nx / Lx)**2 + (ny / Ly)**2)
    X, Y = np.meshgrid(x, y)
    Z = A * np.cos(wnxny * t) * np.sin(knx * X) * np.sin(kny * Y)
    # if both x and y were just numbers, Z will have only one element,
    # so return that:
    if Z.shape == (1,1):
        return Z[0, 0]
    # if Z has only one column or row, convert it into a 1d matrix and
    # return that:
    elif 1 in Z.shape:
        return Z.flatten()
    # otherwise, return the full 2d array:
    else:
        return Z


def make_anim_2d(x_arr, y_arr, z_data, A=DEF_A, Lx=DEF_L, Ly=DEF_L,
                 label=None, t_arr=None):
    '''Create an animation from membrane data.
    inputs:  x_arr:  1d array of x-values.
             y_arr:  1d array of y-values.
             z_data:  3d array of 2d Z matrices, with first index
               corresponding to time, second to y, third to x.
             [A]:  amplitude of oscillation.
             [Lx]:  length of membrane in x-direction.
             [Ly]:  length of membrane in y-direction.
             [label]:  a string to put in the plot legend.  If None, no
               legend is shown.
             [t_arr]:  array of time values; if passed, time will be
               shown in the animation.
    output:  uses the data to create and return a Matplotlib function
             animation object.
    errors:  none.'''

    fig, ax = plt.subplots(subplot_kw={'projection':'3d'})
    X, Y = np.meshgrid(x_arr, y_arr)
    if label is None:
        surf_plot = [ax.plot_surface(X, Y, z_data[0], color='blue',
                                     edgecolor='red')]
    else:
        surf_plot = [ax.plot_surface(X, Y, z_data[0], label=label,
                                     color='blue', edgecolor='red')]   
    ax.set(xlim=(0, Lx), ylim=(0, Ly), zlim=(-A, A),
           xlabel=r"$x$ [m]", ylabel=r"$y$ [m]", zlabel=r"$z$ [m]")
    n_frames = len(z_data)
    if t_arr is not None:
        plt.title(rf"$t$={t_arr[0]:g} s", loc='left')
    if label is not None:
        plt.legend(loc='upper right')
    def update(j, pc):
        pc[0].remove()
        if label is None:
            pc[0] = ax.plot_surface(X, Y, z_data[j], color='blue',
                                    edgecolor='red')
        else:
            pc[0] = ax.plot_surface(X, Y, z_data[j], label=label, color='blue',
                                    edgecolor='red') 
            ax.set(xlim=(0, Lx), ylim=(0, Ly), zlim=(-A, A),
                   xlabel=r"$x$ [m]", ylabel=r"$y$ [m]", zlabel=r"$z$ [m]")
        if t_arr is not None:
            plt.title(rf"$t$={t_arr[j]:g} s", loc='left')
        return pc
    ani = animation.FuncAnimation(fig=fig, func=update, frames=n_frames,
                                  interval=30, fargs=(surf_plot,))
    return ani


def standing_wave_2d_anim(nx, ny, A=DEF_A, c=DEF_C, Lx=DEF_L, Ly=DEF_L,
                          anim_dest='screen', anim_file=None):
    '''Generate data for the motion of a standing wave on a membrane,
    and create an animation that is either displayed or saved as a GIF.
    (This only shows a single standing wave, and cannot show multiple
    ones as with the 1d equivalent.)
    inputs:  nx, ny:  standing wave indexes.
             [A]:  amplitude of oscillation.
             [c]:  speed parameter.
             [Lx]:  length of membrane in x-direction.
             [Ly]:  length of membrane in y-direction.
             [anim_dest]:  'screen' to display the animation on the
               screen, 'save' to save it to a file.  In the latter
               case, anim_file must be passed too.
             [anim_file]:  file name to save the animation to as a GIF,
               if anim_dist is 'save'.  The file name must end with the
               '.gif' extension.  No effect if anim_dest is 'screen'.
    output:  generates data for a standing wave with the specified
             indexes over one full period of the standing wave
             (higher n values will have shorter periods),
             and an animation.  If anim_dest is 'screen', the animation
             is played on the screen; if it is 'save', the animation is
             saved as a GIF with the file name in anim_file.
    errors:  TypeError if nx and/or ny are not integers,, or if
             anim_file is required but is not a string ValueError for
             invalid choice of anim_dest, or if anim_file is required
             but does not end in '.gif'.'''

    if not isinstance(nx, Integral) or not isinstance(ny, Integral):
        raise TypeError("nx and ny must be integers")
    T = (2 / c) / np.sqrt((nx / Lx)**2 + (ny / Ly)**2) # period of wave
    # to not overtax memory, we will use coarser x- and y-grids
    x_arr = np.linspace(0, Lx, num=101)
    y_arr = np.linspace(0, Ly, num=101)
    t_arr = np.linspace(0, T, num=101)
    # note that in the Z matrices returned from standing_wave_2d(),
    # the row indexes (first index) are y, the column (second) are x.
    # thus our z data will be a *3*-dimensional array whose first index
    # is time, second is y, third is x.  this is a very memory-hogging
    # way to do it and there are much better ways.
    z_data = np.zeros((len(t_arr), len(y_arr), len(x_arr)))
    label = rf"$n_x$={nx}, $n_y$={ny}"
    for j in range(len(t_arr)):
        z_data[j, :, :] = standing_wave_2d(nx, ny, x_arr, y_arr, t_arr[j],
                                           A=A, c=c, Lx=Lx, Ly=Ly)
    ani = make_anim_2d(x_arr, y_arr, z_data, A=A, Lx=Lx, Ly=Ly, label=label,
                       t_arr=t_arr)
    match anim_dest:
        case 'screen':
            plt.show()
        case 'save':
            if not isinstance(anim_file, str):
                raise TypeError("animation file name must be a string")
            if anim_file.split('.')[-1].lower() != 'gif':
                raise ValueError("animation file name must end in '.gif'")
            ani.save(anim_file)
        case _:
            raise ValueError("invalid choice for anim_dest")
