r"""
Figures of a finite system: the lattice, the spectrum, the intensity of a state.

Call the methods of **System** first: *spectrum* needs *get_eig*, for example.
Each plot is returned as a Matplotlib figure, to edit or to save with **Save**.
:class:`~tbkit.kspace.KSpace` has its own plotting methods, such as
:meth:`~tbkit.kspace.KSpace.plot_bands`.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray, ArrayLike
import matplotlib.pyplot as plt
from matplotlib.figure import Figure, SubFigure
from matplotlib.axes import Axes
import tbkit.error_handling as error_handling
import tbkit.dos as dos
from tbkit.system import System


#################################
# CLASS PLOT
#################################


class Plot:
    '''
    Plot the results of the classes **Lattice** and **System**.

    Parameters
    ----------
    sys : **System** instance
    colors : List of strings, default None
        One Matplotlib color per sublattice tag, in the order of *lat.tags*.
        None: ``['b', 'r', 'g', 'y', 'm', 'k']``.
    '''

    def __init__(self, sys: System, colors: list[str] | None = None) -> None:
        error_handling.sys(sys)
        self.sys = sys
        if colors is None:
            self.colors = ['b', 'r', 'g', 'y', 'm', 'k']
        else:
            self.colors = colors

    def plt_hopping(self, coor: NDArray, hop: NDArray, c: float, ax: Axes | None = None) -> None:
        '''
        Private method called by *lattice_generic*.
        '''
        if ax is None:
            ax = plt.gca()
        # bonds that wrap around a torus would cross the whole sample
        hop = hop[~self.sys._wrapped(hop['i'].astype(int), hop['j'].astype(int))]
        for i in range(len(hop)):
            ax.plot([coor['x'][hop['i'][i]],
                        coor['x'][hop['j'][i]]],
                        [coor['y'][hop['i'][i]],
                         coor['y'][hop['j'][i]]],
                        'k', lw=c*np.abs(hop['t'][i]))

    def lattice_generic(
        self,
        coor: NDArray,
        ms: float,
        lw: float,
        c: float,
        fs: float,
        axis: bool,
        plt_hop: bool,
        plt_hop_low: bool,
        plt_index: bool,
        figsize: tuple[float, float] | None,
        ax: Axes | None = None,
    ) -> Figure | SubFigure:
        '''
        Private method called by *lattice* and *lattice_hop*.
        '''
        error_handling.positive_real(ms, 'ms')
        error_handling.positive_real(lw, 'lw')
        error_handling.positive_real(c, 'c')
        error_handling.positive_real(fs, 'fs')
        error_handling.boolean(axis, 'axis')
        error_handling.boolean(plt_hop, 'plt_hop')
        error_handling.boolean(plt_hop_low, 'plt_hop_low')
        error_handling.boolean(plt_index, 'plt_index')
        error_handling.tuple_2elem(figsize, 'figsize')
        fig: Figure | SubFigure
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        # hoppings
        if plt_hop:
            error_handling.empty_ndarray(self.sys.hop, 'sys.hop')
            self.plt_hopping(coor, self.sys.hop[self.sys.hop['ang']>=0], c, ax=ax)
        if plt_hop_low:
            error_handling.empty_ndarray(self.sys.hop, 'sys.hop')
            self.plt_hopping(coor, self.sys.hop[self.sys.hop['ang']<0], c, ax=ax)
        # plot sites
        for color, tag in zip(self.colors, self.sys.lat.tags):
            ax.plot(coor['x'][coor['tag'] == tag],
                       coor['y'][coor['tag'] == tag],
                       'o', color=color, ms=ms, markeredgecolor='none')
        ax.set_aspect('equal')
        ax.set_xlim(np.min(coor['x'])-1., np.max(coor['x'])+1.)
        ax.set_ylim(np.min(coor['y'])-1., np.max(coor['y'])+1.)
        if not axis:
            ax.axis('off')
        # plot indices
        if plt_index:
            indices = ['{}'.format(i) for i in range(self.sys.lat.sites)]
            for l, x, y in zip(indices, coor['x'], coor['y']):
                ax.annotate(l, xy=(x, y), xytext=(0, 0),
                                  textcoords='offset points',
                                  ha='right', va='bottom', size=fs)
        plt.draw()
        return fig

    def lattice(
        self,
        ms: float = 20,
        lw: float = 5.,
        c: float = 3.,
        fs: float = 20,
        axis: bool = False,
        plt_hop: bool = False,
        plt_hop_low: bool = False,
        plt_index: bool = False,
        figsize: tuple[float, float] | None = None,
        ax: Axes | None = None,
    ) -> Figure | SubFigure:
        '''
        Plot lattice.

        Parameters
        ----------
        ms : Positive number, default 20
            Markersize.
        lw : Positive number, default 5
            No effect, kept for compatibility: the linewidths are set by *c*.
        c : Positive number, default 3
            Coefficient. Hopping linewidths given by c*|hop['t']|.
        fs : Positive number, default 20
            Fontsize.
        plt_hop : Boolean, default False
            Plot hoppings.
        plt_hop_low : Boolean, default False
            Plot hoppings diagonal low.
        plt_index : Boolean, default False
            Plot site labels.
        axis : Boolean, default False
            Plot axis.
        figsize : Tuple, default None
            Figure size.
        ax : Axes, default None
            Draw on this axis instead of
            creating a figure of its own -- to place several lattices side
            by side in one figure. *figsize* is then ignored.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.lat.coor, 'lat.get_lattice')
        return self.lattice_generic(self.sys.lat.coor, ms, lw, c, fs, axis, plt_hop,
                                                 plt_hop_low, plt_index, figsize, ax)

    def lattice_hop(
        self,
        ms: float = 20,
        lw: float = 5,
        c: float = 3.,
        fs: float = 20,
        axis: bool = False,
        plt_hop: bool = False,
        plt_hop_low: bool = False,
        plt_index: bool = False,
        figsize: tuple[float, float] | None = None,
        ax: Axes | None = None,
    ) -> Figure | SubFigure:
        '''
        Plot lattice in hopping space.

        Parameters
        ----------
        ms : Positive Float, default 20
            Markersize.
        lw : Positive number, default 5
            No effect, kept for compatibility: the linewidths are set by *c*.
        c : Positive Float, default 3
            Coefficient.
            Hopping linewidths given by c*|hop['t']|.
        fs : Positive Float, default 20
            Fontsize.
        axis : Boolean, default False
            Plot axis.
        plt_hop : Boolean, default False
            Plot hoppings.
        plt_hop_low : Boolean, default False
            Plot the hoppings stored with a negative angle.
        plt_index : Boolean, default False
            Plot site labels.
        figsize : Tuple, default None
            Figure size.
        ax : Axes, default None
            Draw on this axis instead of
            creating a figure of its own -- to place several lattices side
            by side in one figure. *figsize* is then ignored.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.coor_hop, 'sys.get_coor_hop')
        return self.lattice_generic(self.sys.coor_hop, ms, lw, c, fs, axis, plt_hop,
                                                 plt_hop_low, plt_index, figsize, ax)


    def spectrum_hist(self, nbr_bins: int = 61, fs: float = 20, lims: tuple[float, float] | None = None) -> Figure:
        """
        Plot the spectrum (real part of the eigenenergies) as a histogram.

        Parameters
        ----------
        nbr_bins : Positive integer, default 61
            Number of bins of the histogram.
        fs : Positive number, default 20
            Fontsize.
        lims : List, lims[0] energy min, lims[1] energy max

        Returns
        -------
        fig : Figure
        """
        error_handling.empty_ndarray(self.sys.en, 'sys.get_eig')
        error_handling.positive_int(nbr_bins, 'nbr_bins')
        error_handling.positive_real(fs, 'fs')
        error_handling.lims(lims)
        fig, ax = plt.subplots()
        en_real = self.sys.en.real
        if lims is None:
            ind_en = np.ones(len(self.sys.en), bool)
        else:
            ind_en = np.ravel(np.argwhere((en_real > lims[0]) & (en_real < lims[1])))
            ax.set_xlim(lims)
        en = en_real[ind_en]
        n, bins, patches = plt.hist(en, bins=nbr_bins, color='b', alpha=0.8)
        ax.set_title('Spectrum', fontsize=fs)
        ax.set_xlabel('$E$', fontsize=fs)
        ax.set_ylabel('number of states', fontsize=fs)
        ax.set_ylim(0, np.max(n)+1)
        for label in ax.xaxis.get_majorticklabels():
            label.set_fontsize(fs)
        for label in ax.yaxis.get_majorticklabels():
            label.set_fontsize(fs)
        return fig

    def dos(
        self,
        broadening: float = 0.05,
        kernel: str = 'gaussian',
        e_grid: ArrayLike | None = None,
        fs: float = 20,
        lw: float = 2.,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        '''
        Plot the (broadened) density of states, see *tbkit.dos.density_of_states*.

        Parameters
        ----------
        broadening : Positive real number, default 0.05
            Kernel width.
        kernel : String, default 'gaussian'
            'gaussian' or 'lorentzian'.
        e_grid : Real ndarray, default None
            Energies at which to
            evaluate the density of states.
        fs : Positive number, default 20
            Fontsize.
        lw : Positive number, default 2
            Linewidth.
        figsize : Tuple, default None
            Figure size.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.en, 'sys.get_eig')
        error_handling.positive_real(fs, 'fs')
        error_handling.positive_real(lw, 'lw')
        error_handling.tuple_2elem(figsize, 'figsize')
        return dos._plot_density_of_states(self.sys.en, e_grid, broadening, kernel, fs, lw, figsize)

    def spectrum(
        self,
        ms: float = 10,
        fs: float = 20,
        lims: tuple[float, float] | None = None,
        tag_pola: str | None = None,
        ipr: bool | None = None,
        petermann: bool | None = None,
    ) -> Figure:
        '''
        Plot the spectrum: the real part of the eigenenergies (blue circles).

        A second axis (red circles) shows one property of the eigenstates, the
        first one requested among *tag_pola*, *ipr* and *petermann*.

        Parameters
        ----------
        ms : Positive number, default 10
            Markersize.
        fs : Positive number, default 20
            Fontsize.
        lims : Pair of real numbers, default None
            Lowest and highest energies shown. None: the whole spectrum.
        tag_pola : String, default None
            Sublattice tag: plot the polarization on this sublattice.
        ipr : Boolean, default None
            Plot the inverse participation ratio.
        petermann : Boolean, default None
            Plot the Petermann factor.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.en, 'sys.get_eig')
        error_handling.positive_real(ms, 'ms')
        error_handling.positive_real(fs, 'fs')
        error_handling.lims(lims)
        fig, ax1 = plt.subplots()
        ax1 = plt.gca()
        x = np.arange(len(self.sys.en))
        if lims is None:
            ax1.set_ylim(np.min(self.sys.en.real)-0.2, np.max(self.sys.en.real)+0.2)
            ind = np.ones(len(self.sys.en), bool)
        else:
            ind = (self.sys.en.real > lims[0]) & (self.sys.en.real < lims[1])
            ax1.set_ylim(lims[0]-0.1, lims[1]+0.1)
        ax1.plot(x[ind], self.sys.en.real[ind], 'ob', markersize=ms)
        ax1.set_title('Spectrum', fontsize=fs)
        ax1.set_xlabel('$n$', fontsize=fs)
        ax1.set_ylabel('$E_n$', fontsize=fs, color='blue')
        for label in ax1.get_yticklabels():
            label.set_color('b')
        if tag_pola:
            error_handling.tag(tag_pola, self.sys.lat.tags)
            fig, ax2 = self.polarization(fig=fig, ax1=ax1, ms=ms, fs=fs, tag_pola=tag_pola, ind=ind)
        elif ipr:
            fig, ax2 = self.ipr(fig=fig, ax1=ax1, ms=ms, fs=fs, ind=ind)
        elif petermann:
            fig, ax2 = self.petermann(fig=fig, ax1=ax1, ms=ms, fs=fs, ind=ind)
        for label in ax1.xaxis.get_majorticklabels():
            label.set_fontsize(fs)
        for label in ax1.yaxis.get_majorticklabels():
            label.set_fontsize(fs)
        xa = ax1.get_xaxis()
        ax1.set_xlim(x[ind][0]-0.5, x[ind][-1]+0.5)
        xa.set_major_locator(plt.MaxNLocator(integer=True))
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def polarization(
        self,
        fig: Figure | None = None,
        ax1: Axes | None = None,
        ms: float = 10.,
        fs: float = 20.,
        lims: tuple[float, float] | None = None,
        tag_pola: str | None = None,
        ind: NDArray | None = None,
    ) -> tuple[Figure, Axes]:
        '''
        Plot sublattice polarization.

        Parameters
        ----------
        fig : Figure, default None
            (used by the method spectrum).
        ax1 : Axis, default None
            (used by the method spectrum).
        ms : Positive Float, default 10
            Markersize.
        fs : Positive Float, default 20
            Fontsize.
        lims : List, lims[0] energy min, lims[1] energy max
        tag_pola : String, default None
            Tag of the sublattice.
        ind : List, default None
            List of indices. (used in the method spectrum).

        Returns
        -------
        fig : Figure
        '''
        if fig is None:
            error_handling.sys(self.sys)
            error_handling.empty_ndarray(self.sys.en, 'sys.get_eig')
            error_handling.positive_real(ms, 'ms')
            error_handling.positive_real(fs, 'fs')
            error_handling.lims(lims)
            fig, ax2 = plt.subplots()
            if lims is None:
                ax2.set_ylim(-0.1, 1.1)
                ind = np.ones(len(self.sys.en), bool)
            else:
                ind = (self.sys.en.real > lims[0]) & (self.sys.en.real < lims[1])
                ax2.set_ylim(lims[0]-0.1, lims[1]+0.1)
        else:
            ax2 = plt.gca().twinx()
        error_handling.empty_ndarray(self.sys.pola, 'sys.get_pola')
        error_handling.tag(tag_pola, self.sys.lat.tags)
        x = np.arange(len(self.sys.en))
        i_tag = self.sys.lat.tags == tag_pola
        ax2.plot(x[ind], np.ravel(self.sys.pola[ind, i_tag]), 'or', markersize=(4*ms)//5)
        ylabel = '$<' + str(tag_pola).upper() + '|' + str(tag_pola).upper() + '>$'
        ax2.set_ylabel(ylabel, fontsize=fs, color='red')
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_xlim(-0.5, x[ind][-1]+0.5)
        for tick in ax2.xaxis.get_major_ticks():
            tick.label1.set_fontsize(fs)
        for label in ax2.get_yticklabels():
            label.set_color('r')
        return fig, ax2

    def ipr(
        self,
        fig: Figure | None = None,
        ax1: Axes | None = None,
        ms: float = 10,
        fs: float = 20,
        lims: tuple[float, float] | None = None,
        ind: NDArray | None = None,
    ) -> tuple[Figure, Axes]:
        '''
        Plot the Inverse Participation Ratio.

        Parameters
        ----------
        fig : Figure, default None
            (used by the method spectrum).
        ax1 : Axis, default None
            (used by the method spectrum).
        ms : Positive Float, default 10
            Markersize.
        fs : Positive Float, default 20
            Fontsize.
        lims : List
            lims[0] energy min, lims[1] energy max.
        ind : List, default None
            List of indices. (used in the method spectrum).

        Returns
        -------
        fig : Figure
        '''
        if fig is None:
            error_handling.sys(self.sys)
            error_handling.empty_ndarray(self.sys.ipr, 'sys.get_ipr')
            error_handling.positive_real(ms, 'ms')
            error_handling.positive_real(fs, 'fs')
            error_handling.lims(lims)
            fig, ax2 = plt.subplots()
            if lims is None:
                ind = np.ones(len(self.sys.en), bool)
            else:
                ind = (self.sys.en.real > lims[0]) & (self.sys.en.real < lims[1])
        else:
            ax2 = plt.gca().twinx()
        error_handling.empty_ndarray(self.sys.ipr, 'sys.get_ipr')
        x = np.arange(len(self.sys.en))
        ax2.plot(x[ind], self.sys.ipr[ind], 'or', markersize=(4*ms)//5)
        ax2.set_ylabel( 'IPR' , fontsize=fs, color='red')
        ax2.set_xlim(-0.5, x[ind][-1]+0.5)
        for tick in ax2.xaxis.get_major_ticks():
            tick.label1.set_fontsize(fs)
        for label in ax2.get_yticklabels():
            label.set_color('r')
        return fig, ax2

    def petermann(
        self,
        fig: Figure | None = None,
        ax1: Axes | None = None,
        ms: float = 10,
        fs: float = 20,
        lims: tuple[float, float] | None = None,
        ind: NDArray | None = None,
    ) -> tuple[Figure, Axes]:
        '''
        Plot the Petermann factor.

        Parameters
        ----------
        fig : Figure, default None
            (used by the method spectrum).
        ax1 : Axis, default None
            (used by the method spectrum).
        ms : Positive Float, default 10
            Markersize.
        fs : Positive Float, default 20
            Fontsize.
        lims : List
            lims[0] energy min, lims[1] energy max.
        ind : List, default None
            List of indices. (used in the method spectrum).

        Returns
        -------
        fig : Figure
        '''
        if fig is None:
            error_handling.sys(self.sys)
            error_handling.empty_ndarray(self.sys.petermann, 'sys.get_petermann')
            error_handling.positive_real(ms, 'ms')
            error_handling.positive_real(fs, 'fs')
            error_handling.lims(lims)
            fig, ax2 = plt.subplots()
            if lims is None:
                ind = np.ones(len(self.sys.en), bool)
            else:
                ind = (self.sys.en.real > lims[0]) & (self.sys.en.real < lims[1])
        else:
            ax2 = plt.gca().twinx()
        error_handling.empty_ndarray(self.sys.petermann, 'sys.get_petermann')
        x = np.arange(len(self.sys.en))
        ax2.plot(x[ind], self.sys.petermann[ind], 'or', markersize=(4*ms)//5)
        ax2.set_ylabel( 'K' , fontsize=fs, color='red')
        ax2.set_xlim(-0.5, x[ind][-1]+0.5)
        for tick in ax2.xaxis.get_major_ticks():
            tick.label1.set_fontsize(fs)
        for label in ax2.get_yticklabels():
            label.set_color('r')
        return fig, ax2

    def spectrum_complex(self, ms: float = 10., fs: float = 20., lims: tuple[float, float] | None = None) -> Figure:
        '''
        Plot complex value eigenenergies, real part (blue circles),
        and imaginary part (red circles).

        Parameters
        ----------
        ms : Positive Float, default 10
            Markersize.
        fs : Positive Float, default 20
            Font size.
        lims : List
            lims[0] energy min, lims[1] energy max.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.en, 'sys.get_eig')
        error_handling.positive_real(ms, 'ms')
        error_handling.positive_real(fs, 'fs')
        error_handling.lims(lims)
        fig, ax1 = plt.subplots()
        ax1 = plt.gca()
        x = np.arange(len(self.sys.en))
        if lims is None:
            ax1.set_ylim(min(np.min(self.sys.en.real), np.min(self.sys.en.imag))-0.2,
                             max(np.max(self.sys.en.real), np.max(self.sys.en.imag))+0.2)
            ind = np.ones(len(self.sys.en), bool)
        else:
            ind = (self.sys.en.real > lims[0]) & (self.sys.en.real < lims[1])
            ax1.set_ylim(lims[0]-0.1, lims[1]+0.1)
        ax1.plot(x[ind], self.sys.en.real[ind], 'ob', markersize=ms)
        ax1.plot(x[ind], self.sys.en.imag[ind], 'or', markersize=ms)
        ax1.set_title('Spectrum', fontsize=fs)
        ax1.set_xlabel('$n$', fontsize=fs)
        ax1.set_ylabel('Re '+r'$E_n$'+',    Im '+r'$E_n$', fontsize=fs)
        for label in ax1.xaxis.get_majorticklabels():
            label.set_fontsize(fs)
        for label in ax1.yaxis.get_majorticklabels():
            label.set_fontsize(fs)
        xa = ax1.get_xaxis()
        ax1.set_xlim(x[ind][0]-0.1, x[ind][-1]+0.1)
        xa.set_major_locator(plt.MaxNLocator(integer=True))
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def intensity_1d(
        self, intensity: NDArray, ms: float = 20., lw: float = 2., fs: float = 20.,
        title: str = r'$|\psi^{(j)}|^2$',
    ) -> Figure:
        r'''
        Plot intensity for 1D lattices.

        Parameters
        ----------
        intensity : np.array
            Field intensity.
        ms : Positive Float, default 20
            Markersize.
        lw : Positive Float, default 2
            Linewith, connect sublattice sites.
        fs : Positive Float, default 20
            Font size.
        title : String
            Default value '$|\psi^{(j)}|^2$'. Figure title.

        Returns
        -------
        fig : Figure
        '''
        error_handling.ndarray(intensity, 'intensity', self.sys.lat.sites)
        error_handling.empty_ndarray(self.sys.lat.coor, 'sys.get_lattice')
        error_handling.positive_real(ms, 'ms')
        error_handling.positive_real(lw, 'lw')
        error_handling.positive_real(fs, 'fs')
        error_handling.string(title, 'title')
        fig, ax = plt.subplots()
        ax.set_xlabel('$j$', fontsize=fs)
        ax.set_ylabel(title, fontsize=fs)
        ax.set_title(title, fontsize=fs)
        for t, c in zip(self.sys.lat.tags, self.colors):
            plt.plot(self.sys.lat.coor['x'][self.sys.lat.coor['tag'] == t],
                        intensity[self.sys.lat.coor['tag'] == t],
                        '-o', color=c, ms=ms, lw=lw)
        plt.xlim(-1., self.sys.lat.sites)
        plt.ylim(0., np.max(intensity)+.05)
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def intensity_disk(
        self,
        intensity: NDArray,
        s: float = 200.,
        fs: float = 20.,
        lims: tuple[float, float] | None = None,
        figsize: tuple[float, float] | None = None,
        title: str = r'$|\psi|^2$',
    ) -> Figure:
        r'''
        Plot the intensity. Colormap with identical disk shape.

        Parameters
        ----------
        intensity : np.array
            Field intensity.
        s : Positive number, default 200
            Disk size.
        fs : Positive number, default 20
            Fontsize.
        lims : List, default None
            Colormap limits.
        figsize : Tuple, default None
            Figure size.
        title : String, default '$|\psi|^2$'
            Title.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.lat.coor, 'sys.get_lattice')
        error_handling.ndarray(intensity, 'intensity', self.sys.lat.sites)
        error_handling.positive_real(s, 's')
        error_handling.positive_real(fs, 'fs')
        error_handling.tuple_2elem(figsize, 'figsize')
        error_handling.string(title, 'title')
        fig, ax = plt.subplots(figsize=figsize)
        plt.title(title, fontsize=fs+5)
        map_red = plt.get_cmap('Reds')
        if lims is None:
            lims = (0., np.max(intensity))
            y_ticks = ['0', 'max']
        else:
            y_ticks = [str(v) for v in lims]
        plt.scatter(self.sys.lat.coor['x'], self.sys.lat.coor['y'], c=intensity, s=s,
                         cmap=map_red, vmin=lims[0], vmax=lims[1])
        cbar = plt.colorbar(ticks=lims)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(np.min(self.sys.lat.coor['x'])-1., np.max(self.sys.lat.coor['x'])+1.)
        ax.set_ylim(np.min(self.sys.lat.coor['y'])-1., np.max(self.sys.lat.coor['y'])+1.)
        cbar.ax.set_yticklabels([y_ticks[0], y_ticks[1]])
        cbar.ax.tick_params(labelsize=fs)
        ax.set_aspect('equal')
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def intensity_area(
        self,
        intensity: NDArray,
        s: float = 1000.,
        lw: float = 1.,
        fs: float = 20.,
        plt_hop: bool = False,
        figsize: tuple[float, float] | None = None,
        title: str = r'$|\psi|^2$',
    ) -> Figure:
        r'''
        Plot the intensity. Intensity propotional to disk shape.

        Parameters
        ----------
        intensity : np.array
            Intensity.
        s : Positive Float, default 1000
            Circle size given by 100 * s * intensity.
        lw : Positive Float, default 1
            Hopping linewidths.
        fs : Positive Float, default 20
            Fontsize.
        plt_hop : Boolean, default False
            Plot hoppings.
        figsize : Tuple, default None
            Figure size.
        title : String, default '$|\psi|^2$'
            Figure title.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.sys.lat.coor, 'sys.get_lattice')
        error_handling.ndarray(intensity, 'intensity', self.sys.lat.sites)
        error_handling.positive_real(s, 's')
        error_handling.positive_real(fs, 'fs')
        error_handling.boolean(plt_hop, 'plt_hop')
        error_handling.tuple_2elem(figsize, 'figsize')
        error_handling.string(title, 'title')
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlabel('$i$', fontsize=fs)
        ax.set_ylabel('$j$', fontsize=fs)
        ax.set_title(title, fontsize=fs)
        if plt_hop:
            hop = self.sys.hop[~self.sys._wrapped(self.sys.hop['i'].astype(int),
                                                                       self.sys.hop['j'].astype(int))]
            plt.plot([self.sys.lat.coor['x'][hop['i'][:]],
                             self.sys.lat.coor['x'][hop['j'][:]]],
                            [self.sys.lat.coor['y'][hop['i'][:]],
                             self.sys.lat.coor['y'][hop['j'][:]]],
                            'k', lw=lw)
        for tag, color in zip(self.sys.lat.tags, self.colors):
            plt.scatter(self.sys.lat.coor['x'][self.sys.lat.coor['tag'] == tag],
                        self.sys.lat.coor['y'][self.sys.lat.coor['tag'] == tag],
                        s=100*s*intensity[self.sys.lat.coor['tag'] == tag],
                        c=color, alpha=0.5)
        ax.set_aspect('equal')
        ax.axis('off')
        x_lim = (np.min(self.sys.lat.coor['x'])-2., np.max(self.sys.lat.coor['x'])+2.)
        y_lim = (np.min(self.sys.lat.coor['y'])-2., np.max(self.sys.lat.coor['y'])+2.)
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def butterfly(
        self,
        betas: NDArray,
        butterfly: NDArray,
        lw: float = 1.,
        fs: float = 20.,
        lims: tuple[float, float] | None = None,
        title: str = '',
    ) -> Figure:
        '''
        Plot energies depending on the strain (see
        *GrapheneSystem.get_butterfly*). The energy levels plotted are the
        ones lying in *lims* at the smallest strain.

        Parameters
        ----------
        betas : np.array
            Strain values, shape (N,).
        butterfly : np.array
            Eigenvalues, shape (N, sites).
        lw : Positive Float, default 1
            Linewidths.
        fs : Positive Float, default 20
            Fontsize.
        lims : List, lims[0] energy min, lims[1] energy max
        title : String, default ''
            Figure title. If empty, 'Energies depending on strain'.

        Returns
        -------
        fig : Figure
        '''
        error_handling.ndarray_empty(betas, 'betas')
        error_handling.ndarray_empty(butterfly, 'butterfly')
        error_handling.positive_real(lw, 'lw')
        error_handling.positive_real(fs, 'fs')
        error_handling.lims(lims)
        error_handling.string(title, 'title')
        i_beta_min = np.argmin(np.abs(betas))
        if lims is None:
            lims = (butterfly[i_beta_min, 0], butterfly[i_beta_min, -1])
        ind_en = np.ravel(np.argwhere((butterfly[i_beta_min, :] > lims[0]) &
                                                       (butterfly[i_beta_min, :] < lims[1])))
        fig, ax = plt.subplots()
        plt.xlabel(r'$\beta/\beta_{max}$', fontsize=fs)
        plt.ylabel('$E$', fontsize=fs)
        ax.set_title(title if title else 'Energies depending on strain', fontsize=fs)
        plt.yticks(np.arange(lims[0], lims[1]+1, (lims[1]-lims[0])/4), fontsize=fs)
        plt.ylim(lims)
        beta_max = np.max(np.abs(betas))
        plt.xticks([-beta_max, -0.5*beta_max, 0, 
                        0.5*beta_max, beta_max], fontsize=fs)
        ax.set_xticklabels(('-1', '-1/2', '0', '1/2', '1'))
        plt.xlim(betas[0], betas[-1])
        for i in ind_en:
            plt.plot(betas, butterfly[:, i], 'b', lw=lw)
        fig.set_layout_engine('tight')
        plt.draw()
        return fig

    def show(self) -> None:
        '''
        Display the open figures.

        Calls ``plt.show()``: in a script, the program waits until the windows are
        closed.
        '''
        plt.show()


# Backward-compatible lowercase alias (pre-0.2 API).
plot = Plot
