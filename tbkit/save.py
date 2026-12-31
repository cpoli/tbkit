r"""
Save figures and animations to files.

The files go to ``figs/<dir_name>`` by default, with names that can carry the
parameters of the calculation.
"""
from __future__ import annotations

import os
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
import tbkit.error_handling as error_handling


#################################
# CLASS SAVE
#################################


class Save():
    '''
    Create folder and save figures / animations obtained via
    **Plot** or **Propagation**.

    Parameters
    ----------
    dir_name : String
        Name of the sub-directory the figures are stored in.
    dir_main : String, default None
        Path of the main directory.
        If None, figures are stored under ``'figs/'``.
    params : Dictionary, default None
        Parameters appended to file names.
    file_format : String, default 'png'
        Extension of the figure files.
    '''
    def __init__(
        self,
        dir_name: str,
        dir_main: str | None = None,
        params: dict | None = None,
        file_format: str = 'png',
    ) -> None:
        error_handling.string(dir_name, 'dir_name')
        error_handling.string(dir_main, 'dir_main')
        error_handling.file_format(file_format)
        self.params = {} if params is None else params
        self.file_format = file_format
        if dir_main is None:
            self.dir_main = 'figs'
        else:
            self.dir_main = dir_main
        self.dir_name = os.path.join(self.dir_main, dir_name)
        self.create_dir()

    def create_dir(self) -> None:
        '''
        Create the directory *dir_name* (and *dir_main*) if it does not exist.

        Called when the instance is created.
        '''
        if not os.path.exists(self.dir_main):
            os.makedirs(self.dir_main)
        if not os.path.exists(self.dir_name):
            os.makedirs(self.dir_name)

    def file_name(self) -> str:
        '''
        Suffix built from *params*, which *fig* appends to the names of the files.

        Returns
        -------
        file_name : String
            ``_key`` followed by the value, for each parameter. Values are written
            as complex numbers, with commas for decimal points.
        '''
        file_name = ''
        for key, val in self.params.items():
            file_name += '_' + key + str(complex(val+0)).replace('.', ',')
        return file_name

    def fig(self, fig: Figure, name: str) -> None:
        '''
        Save the figure in the directory *dir_name*.

        *params* is added to the file name (see *file_name*).

        Parameters
        ----------
        fig : Matplotlib fig
        name : String
            First part of the file name.
        '''
        error_handling.fig(fig)
        error_handling.string(name, 'name')
        name_file = os.path.join(self.dir_name,
                                              name + self.file_name() + '.' + self.file_format)
        fig.savefig(name_file, format=self.file_format)

    def fig_lat(self, fig: Figure, name: str) -> None:
        '''
        Save the figure in the directory *dir_name*.

        Same as *fig*, without *params* in the file name.

        Parameters
        ----------
        fig : Matplotlib fig
        name : String
            File name, without extension.
        '''
        error_handling.fig(fig)
        error_handling.string(name, 'name')
        name_file = os.path.join(self.dir_name, name + '.' + self.file_format)
        fig.savefig(name_file, format=self.file_format)

    def ani(self, ani: FuncAnimation, name: str, fps: int = 10) -> None:
        '''
        Save the animation, as MP4, in the directory *dir_name*.

        Parameters
        ----------
        ani : Matplotlib FuncAnimation
        name : String
            First part of the file name.
        fps : Positive integer, default 10
            Frames per second.
        '''
        error_handling.ani(ani)
        error_handling.string(name, 'name')
        error_handling.positive_int(fps, 'fps')
        name_file = os.path.join(self.dir_name, name + '.mp4')
        ani.save(name_file, fps=fps, extra_args=['-vcodec', 'libx264'])


# Backward-compatible lowercase alias (pre-0.2 API).
save = Save
