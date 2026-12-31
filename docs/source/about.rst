About tbkit
===========

Cite tbkit
----------

If you use tbkit in your research, please cite the release you used:

.. parsed-literal::

   @software{tbkit,
     author  = {Poli, Charles},
     title   = {{tbkit: a Tight-Binding package}},
     version = {|cite_version|},
     year    = {|cite_year|},
     doi     = {|cite_doi|},
     url     = {https://cpoli.github.io/tbkit/}
   }

This is the entry of the latest release, |cite_version|. Each release has its
own DOI on Zenodo: if you used an older one (``tbkit.__version__`` says
which), cite that one.

How results are checked
-----------------------

- Every gallery example checks its key numbers with ``assert``, and the
  documentation build runs them.
- The ports in the :doc:`migration guides <coming_from>` are run with their
  assertions.
- The test suite covers every line of the package.

What changed
------------

The `changelog <https://github.com/cpoli/tbkit/blob/master/CHANGELOG.md>`__
lists each release. An entry for a bug fix says which numbers were wrong, and
why. The `roadmap <https://github.com/cpoli/tbkit/blob/master/ROADMAP.md>`__
says what is planned.

Get help or contribute
----------------------

- Report a bug or ask for a feature in the `issues
  <https://github.com/cpoli/tbkit/issues>`__.
- To contribute, install the test tools and run the suite from a clone:

  .. code-block:: bash

     pip install -e ".[test]"
     pytest tests/

License
-------

tbkit is free software under the `BSD 3-Clause license
<https://github.com/cpoli/tbkit/blob/master/LICENSE>`__.
