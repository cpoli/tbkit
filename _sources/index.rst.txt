.. Google Search Console ownership check (same token as cpoli.github.io).
.. meta::
   :google-site-verification: -kU_m9kdHUpm0800RreI0ftx_vcH5XIWWkT0mzcWWTE

tbkit: Tight-Binding Models in Python
=====================================

.. toctree::
    :hidden:

    Get started <getting_started/index>
    Learn <learn/index>
    Find a function <how_to>
    Examples <api/gallery/index>
    History <history/index>
    API <tbkit>
    Switch to tbkit <coming_from>
    About <about>

**tbkit** builds and solves **tight-binding** models in Python: band
structures, topology, transport, disorder, interactions and more, for research
and for teaching. It needs only NumPy, SciPy and matplotlib.

.. code-block:: bash

    pip install tbkit        # or: conda install -c conda-forge tbkit

.. grid:: auto
    :gutter: 2

    .. grid-item::

        .. button-ref:: getting_started/quickstart
            :ref-type: doc
            :color: primary

            Start in five minutes

    .. grid-item::

        .. button-ref:: api/gallery/index
            :ref-type: doc
            :color: primary
            :outline:

            Browse the examples

    .. grid-item::

        .. button-ref:: history/index
            :ref-type: doc
            :color: primary
            :outline:

            Explore the history

.. image:: _static/images/readme_hero.png
   :alt: Graphene's Dirac cone, Hofstadter's butterfly, and helical edge states of a Kane-Mele ribbon, all computed with tbkit
   :width: 100%

A first calculation
-------------------

The bands of graphene, then the Chern number of the Haldane model:

.. code-block:: python

    from tbkit import KSpace, lattices, models
    from tbkit.kspace import high_symmetry_path

    graphene = KSpace(lattices.honeycomb())
    graphene.set_hopping([{'n': 1, 't': -2.7}])      # nearest neighbours, in eV

    points, labels = high_symmetry_path(graphene.lat)
    graphene.k_path(points, nk=60)
    fig = graphene.plot_bands(node_labels=labels)
    fig.savefig('graphene.png')

    print(models.haldane().chern_number(bands=[0]))  # 1.0

Where to start
--------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: I am new to tbkit
      :link: getting_started/quickstart
      :link-type: doc

      A flake, a band structure and an edge state, in five steps.

   .. grid-item-card:: I am learning the physics
      :link: learn/index
      :link-type: doc

      A tutorial, and a course module that runs in the browser.

   .. grid-item-card:: I know what I want to compute
      :link: how_to
      :link-type: doc

      Tasks, with the function for each and an example.

   .. grid-item-card:: I use Kwant, PythTB or another code
      :link: coming_from
      :link-type: doc

      The same tasks side by side, and one-line conversion of models.

   .. grid-item-card:: I want a script to adapt
      :link: api/gallery/index
      :link-type: doc

      Complete examples with their figures.

   .. grid-item-card:: I need the details of a function
      :link: tbkit
      :link-type: doc

      The API reference, by topic.

History of tight-binding
------------------------

From Bloch's theorem in 1928 to Floquet and non-Hermitian lattices: the
:doc:`breakthroughs of the field </history/index>`, in order, each with a
tbkit example that reproduces it.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Models
      :link: history/models_breakthroughs
      :link-type: doc

      Bloch's theorem, Slater-Koster, k·p, Wannier functions.

   .. grid-item-card:: Fields, strain and disorder
      :link: history/fields_breakthroughs
      :link-type: doc

      Peierls substitution, Landau levels, Hofstadter's butterfly, localization.

   .. grid-item-card:: Topology
      :link: history/topology_breakthroughs
      :link-type: doc

      Berry phases, Chern and Z2 numbers, Weyl points, higher-order phases.

   .. grid-item-card:: Response and transport
      :link: history/response_breakthroughs
      :link-type: doc

      Hall effects, Landauer transport, Klein tunnelling, optics, screening.

   .. grid-item-card:: Interactions
      :link: history/interactions_breakthroughs
      :link-type: doc

      Flat bands, the Hubbard model, altermagnets, density waves, superconductivity.

   .. grid-item-card:: Driven and open systems
      :link: history/driven_breakthroughs
      :link-type: doc

      Wavepackets, Floquet lattices, non-Hermitian bands.

What you can compute
--------------------

Building and solving models
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Finite lattices, defects, several orbitals per site, real space to k-space
and back, k·p models discretized into lattice models, saved models and
Wannier90 imports, parameters fitted to reference bands, maximally
localized Wannier functions, and solvers for very large lattices.

.. image:: _static/images/readme_models.png
   :alt: An impurity bound state, Slater-Koster sp3 graphene bands with overlaps, and the kernel polynomial method on 45,000 sites
   :width: 100%

Examples: :doc:`Tight-binding basics </api/gallery/tight_binding/index>` ·
:doc:`Building models </api/gallery/models/index>` ·
:doc:`Orbitals </api/gallery/orbitals/index>` ·
:doc:`Large systems </api/gallery/large_scale/index>`.
History: :doc:`breakthroughs in models </history/models_breakthroughs>`.

Fields, strain and disorder
~~~~~~~~~~~~~~~~~~~~~~~~~~~

What happens to a lattice under a magnetic field (Peierls substitution),
under strain, and with disorder, and quasicrystals, which have no period
at all.

.. image:: _static/images/readme_fields.png
   :alt: Graphene's sqrt(n) Landau ladder, triaxial strain as a pseudo-magnetic field, and Anderson localization
   :width: 100%

Examples: :doc:`Magnetic field </api/gallery/magnetic_field/index>` ·
:doc:`Strain </api/gallery/strain/index>` ·
:doc:`Disorder </api/gallery/disorder/index>`.
History: :doc:`breakthroughs in fields, strain and disorder </history/fields_breakthroughs>`.

Band topology
~~~~~~~~~~~~~

Chern numbers, Berry phases, the Z2 invariant (and the four 3D indices),
spin and mirror Chern numbers, the Bott index and entanglement spectrum,
Weyl points and their chirality, Kitaev's Majorana number, quantum geometry,
symmetry classes, higher-order and 3D topological phases.

.. image:: _static/images/readme_topology.png
   :alt: Berry curvature of the Haldane model, the Kane-Mele Z2 Wannier flow, and the four corner states of a quadrupole insulator
   :width: 100%

Examples: :doc:`Topology </api/gallery/topology/index>` ·
:doc:`Higher-order topology </api/gallery/higher_order/index>` ·
:doc:`Three dimensions </api/gallery/three_dimensions/index>`.
History: :doc:`breakthroughs in band topology </history/topology_breakthroughs>`.

Response and transport
~~~~~~~~~~~~~~~~~~~~~~

Hall conductivities at any Fermi level (with the orbital magnetization,
Nernst and thermal Hall responses), Landauer transport between leads
(with spin densities, spin currents and torques), the transient currents
of a voltage pulse, semiclassical transport of a
metal (conductivity, thermopower, magnetoresistance),
linear and nonlinear optical response, and the response at a finite wave
vector (nesting, screening, plasmons, spin waves, impurities).

.. image:: _static/images/readme_response.png
   :alt: The anomalous Hall conductivity of the Haldane model, the conductance steps of a quantum point contact, and graphene's universal absorption
   :width: 100%

Examples: :doc:`Hall effects </api/gallery/hall_effects/index>` ·
:doc:`Transport </api/gallery/transport/index>` ·
:doc:`Optics </api/gallery/optics/index>` ·
:doc:`Screening </api/gallery/screening/index>`.
History: :doc:`breakthroughs in response and transport </history/response_breakthroughs>`.

Flat bands and interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Flat bands from lattice geometry and from a moiré twist, disorder
projected onto one band, the Hubbard model in mean field, density waves and electron crystals, lattice
distortions, and superconductivity.

.. image:: _static/images/readme_interactions.png
   :alt: The flat bands of twisted bilayer graphene, magnetic zigzag edges in Hubbard mean field, and the Majorana end modes of a Kitaev chain
   :width: 100%

Examples: :doc:`Flat bands </api/gallery/flat_bands/index>` ·
:doc:`Moiré </api/gallery/moire/index>` ·
:doc:`Correlations </api/gallery/correlations/index>` ·
:doc:`Superconductivity </api/gallery/superconductivity/index>`.
History: :doc:`breakthroughs in interactions </history/interactions_breakthroughs>`.

Driven and open systems
~~~~~~~~~~~~~~~~~~~~~~~

Wavepacket dynamics, periodically driven (Floquet) lattices, and
non-Hermitian bands with exceptional points.

.. image:: _static/images/readme_driven.png
   :alt: Bloch oscillations in a tilted chain, the Floquet bands of graphene in circularly polarized light, and the non-Hermitian skin effect
   :width: 100%

Examples: :doc:`Dynamics </api/gallery/dynamics/index>` ·
:doc:`Floquet </api/gallery/floquet/index>` ·
:doc:`Non-Hermitian </api/gallery/non_hermitian/index>`.
History: :doc:`breakthroughs in driven and open systems </history/driven_breakthroughs>`.

.. rubric:: Related toolkits

Sibling Python toolkits for learning and teaching, built the same way. For
physics beyond tight-binding, see physicskit.

- `blockchainkit <https://cpoli.github.io/blockchainkit/>`__ -- cryptography, consensus and blockchain systems
- `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ -- computational chemistry
- `cybersecuritykit <https://cpoli.github.io/cybersecuritykit/>`__ -- cybersecurity
- `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__ -- Earth-system science
- `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ -- computational engineering
- `financialkit <https://cpoli.github.io/financialkit/>`__ -- quantitative finance
- `generativeaikit <https://cpoli.github.io/generativeaikit/>`__ -- language models and generative AI
- `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ -- computational mathematics
- `physicskit <https://cpoli.github.io/physicskit/>`__ -- computational physics
