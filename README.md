<p align="center">
  <picture>
    <source srcset="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyspi/main/img/pyspi_logo_darkmode.png" media="(prefers-color-scheme: dark)">
    <img src="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyspi/main/img/pyspi_logo.png" alt="pyspi logo" height="200"/>
  </picture>
</p>

<h1 align="center"><em>pyspi</em>: Python Toolkit of Statistics for Pairwise Interactions</h1>



<p align="center">
 	<a href="https://doi.org/10.5281/zenodo.5787485"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.5787485.svg" alt="DOI: 10.5281/zenodo.5787485" height="20"/></a>
    <a href="https://www.gnu.org/licenses/gpl-3.0"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later" height="20"/></a>
    <a href="https://github.com/DynamicsAndNeuralSystems/pyspi/actions/workflows/run_unit_tests.yaml"><img src="https://github.com/DynamicsAndNeuralSystems/pyspi/actions/workflows/run_unit_tests.yaml/badge.svg" height="20"/></a><br>
    <a href="https://www.python.org"><img src="https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.11 | 3.12 | 3.13"></a><br>
    <a href="https://pepy.tech/projects/pyspi"><img src="https://static.pepy.tech/personalized-badge/pyspi?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=BLUE&left_text=downloads" alt="pyspi downloads" height="20"/></a>
</p>

<p align="center">
  <a href="https://time-series-features.gitbook.io/pyspi/">Documentation</a> &nbsp;·&nbsp;
  <a href="https://github.com/DynamicsAndNeuralSystems/pyspi/tree/main/tutorials">Tutorials</a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.1038/s43588-023-00519-x">Nat Comp Sci Paper</a> (<a href="https://rdcu.be/dn3JB">free to read</a>, <a href="https://arxiv.org/abs/2201.11941">arXiv preprint</a>)
</p>

_pyspi_ is a comprehensive python library for computing statistics of pairwise interactions (SPIs) from multivariate time-series (MTS) data.
The toolbox provides easy access to hundreds of methods for evaluating the relationship between pairs of time series, from simple statistics (like correlation) to advanced multi-step algorithms (like Granger causality).
The code is licensed under the [GNU General Public License](https://www.gnu.org/licenses/gpl-3.0), version 3 or any later version (GPL-3.0-or-later).

_pyspi_ has a sister package for univariate time series, [_pyhctsa_](https://github.com/DynamicsAndNeuralSystems/pyhctsa), which computes over 6300 interpretable features of a single time series.
The two share the highly comparative approach: a large library of interpretable methods, compared on data rather than chosen in advance.
They also share a common design: method sets defined in YAML, and the same quality codes for values that are not appropriate for the input.
You can use _pyhctsa_ to characterise each time series, and _pyspi_ to characterise how pairs of them interact, as in [Bryant et al. (2024)](https://doi.org/10.1371/journal.pcbi.1012692).

**Feel free to reach out for help with real-world applications.**
Feedback is much appreciated through [issues](https://github.com/DynamicsAndNeuralSystems/pyspi/issues), or [pull requests](https://github.com/DynamicsAndNeuralSystems/pyspi/pulls).

| Section       | Description           |
|:--------------|:----------------------|
| [Installation](#installation-)       | Installing _pyspi_                                           |
| [Getting Started](#getting-started-) | A quick introduction on how to get started with _pyspi_      |
| [Choosing an SPI set](#choosing-an-spi-set) | The bundled SPI sets, and how to pick one |
| [Documentation](#documentation-)     | Where to find usage guides, the SPI descriptions and the API reference |
| [Contributing to _pyspi_](#contributing-to-pyspi-) | How to contribute, and how to request an SPI |
| [Acknowledgement](#acknowledgement-) | A citation for _pyspi_ for scholarly articles                |
| [Our Contributors](#our-contributors-) | A summary of our primary contributors                        |
<hr style="border-top: 3px solid #bbb;">

## Installation 📥

_pyspi_ requires **Python 3.11 or newer**.

> **Upgrading from 2.x?** Version 3.0 removes the Java/JIDT dependency and changes the `Calculator` API.
> See the [CHANGELOG](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/CHANGELOG.md#migrating-from-2x) for the migration table.

```bash
pip install pyspi
```

Installing into a dedicated environment is strongly recommended; the [installation guide](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/installation) covers environments, optional extras and troubleshooting.
To develop _pyspi_ itself, see [CONTRIBUTING.md](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/CONTRIBUTING.md).

## Getting Started 🚀

```python
import numpy as np
from pyspi.calculator import Calculator

dataset = np.random.randn(5, 500)      # 5 processes, 500 observations
calc = Calculator(dataset=dataset)     # z-scores each process by default
calc.compute()                         # compute every SPI

calc.table                             # rows = processes, columns = (SPI, process)
calc.table["cov_EmpiricalCovariance"]  # one SPI's 5x5 matrix
calc.quality                           # one code per cell: 0 good, else why it is NaN
calc.save("results.npz")
```

Or from the command line:

```bash
python -m pyspi compute --data ts.npy --config benchmarked_p90 --output results.npz
```

Every value is a finite number or NaN, and `calc.quality` says why a value is NaN: an error, or an SPI that is not appropriate for the data.
The [getting-started guide](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/walkthrough-tutorials/getting-started-a-simple-demonstration) covers data layout, quality codes, feature vectors for machine learning, saving and loading, and parallel computation.

The [tutorial notebooks](https://github.com/DynamicsAndNeuralSystems/pyspi/tree/main/tutorials) walk through the 3.0 API, and two case studies show how to find the SPIs that suit a classification problem: compute broadly, let the data select, then interpret the winners.
The [walkthrough tutorials](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/walkthrough-tutorials) in the online documentation apply _pyspi_ to real data (some are still written for 2.x).

## Choosing an SPI set

Computing all 238 SPIs is expensive, and cost grows steeply in both the number of processes *M* and the series length *T*.
`config=` takes either a bundled name or a path to your own YAML:

| `config=` | SPIs | Use when |
|:----------|-----:|:---------|
| `"full"` (default) | 238 | You want everything and can afford it. |
| `"benchmarked_p99"` | 229 | Everything in the 3.0 `full` except `bary_softdtw_corr` and `gpfit_RBF`, which cost more than the other 229 together. |
| `"benchmarked_p95"` | 213 | p90 plus costlier settings of its methods. |
| `"benchmarked_p90"` | 207 | Large batches. |
| `"benchmarked_p80"` | 185 | Cost-constrained sweeps. |

Each `benchmarked_p<N>` set holds about the cheapest *N*% of the 231 SPIs that `full` had in 3.0; the SPIs added since are in `full` only.
[SPI Subsets](https://time-series-features.gitbook.io/pyspi/information-about-pyspi/spis/spi-subsets) explains how they were chosen and describes the other bundled sets; [Creating a reduced SPI set](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/advanced-usage/creating-a-reduced-spi-set) shows how to build your own.
For large batches of datasets, see [Running at scale](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/advanced-usage/distributing-calculations-on-a-cluster).

## Documentation 📖

The [online documentation](https://time-series-features.gitbook.io/pyspi/) has the full usage guides:

- [Installation](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/installation) and [getting started](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/walkthrough-tutorials/getting-started-a-simple-demonstration)
- [Running at scale](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/advanced-usage/distributing-calculations-on-a-cluster) and [frequency bands](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/advanced-usage/frequency-bands)
- [Table of SPIs and descriptions](https://time-series-features.gitbook.io/pyspi/information-about-pyspi/spis)
- [FAQ](https://time-series-features.gitbook.io/pyspi/installing-and-using-pyspi/usage/faq)
- [Reading direction from a directed SPI](docs/reading_direction.md): when the larger of the two entries for a pair is the driver, and when it is not
- [API Reference](https://time-series-features.gitbook.io/pyspi/information-about-pyspi/api-reference)
- [Development guide](https://time-series-features.gitbook.io/pyspi/development/development)

The SPI tables and descriptions there still describe the 2.x set; for 3.0, [`full.yaml`](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/pyspi/configs/full.yaml) lists every bundled SPI, each SPI class's docstring describes it, and [`docs/spi_changes_2.0.2_to_3.0.0.md`](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/docs/spi_changes_2.0.2_to_3.0.0.md) lists what was added, removed and renamed.

## Contributing to _pyspi_ 👨‍👨‍👦‍👦
Contributions are welcome: see the [contribution guidelines](https://time-series-features.gitbook.io/pyspi/development/development/contributing-to-pyspi) and our [code of conduct](https://time-series-features.gitbook.io/pyspi/development/development/code-of-conduct), and [CONTRIBUTING.md](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/CONTRIBUTING.md) for the code and docstring conventions.
To request an SPI, please [open an issue](https://github.com/DynamicsAndNeuralSystems/pyspi/issues) with a link to the paper that describes it.

## Acknowledgement 👍

If you use this software, please read and cite this article:

- &#x1F4D7; O.M. Cliff, A.G. Bryant, J.T. Lizier, N. Tsuchiya, B.D. Fulcher. [Unifying pairwise interactions in complex dynamics](https://doi.org/10.1038/s43588-023-00519-x), _Nature Computational Science_ (2023).

Note that [preprint](https://arxiv.org/abs/2201.11941) and [free-to-read](https://rdcu.be/dn3JB) versions of this article are available.

<details closed>
    <summary>Click here for a BibTex reference:</summary>

```
@article{Cliff2023:UnifyingPairwiseInteractions,
	title = {Unifying pairwise interactions in complex dynamics},
	volume = {3},
	issn = {2662-8457},
	url = {https://www.nature.com/articles/s43588-023-00519-x},
	doi = {10.1038/s43588-023-00519-x},
	number = {10},
	journal = {Nature Computational Science},
	author = {Cliff, Oliver M. and Bryant, Annie G. and Lizier, Joseph T. and Tsuchiya, Naotsugu and Fulcher, Ben D.},
	month = sep,
	year = {2023},
	pages = {883--893},
}
```

</details>

## Other highly comparative toolboxes 🧰
If you are interested in trying other highly comparative toolboxes like _pyspi_, see the below list:

- [_pyhctsa_](https://github.com/DynamicsAndNeuralSystems/pyhctsa), _pyspi_'s sister package, computes over 6300 features of univariate time series in Python, with the same design as _pyspi_.
- [_hctsa_](https://github.com/benfulcher/hctsa), the _highly comparative time-series analysis_ toolkit for Matlab, computes 6392 time-series features from univariate time series.
- [_hcga_](https://github.com/barahona-research-group/hcga), a _highly comparative graph analysis_ toolkit, computes several thousands of graph features directly from any given network.


## Our Contributors 🌟
We are thankful for the contributions of each and everyone who has helped make this project better. 
Whether you've added a line of code, improved our documentation, or reported an issue, your contributions are greatly appreciated! 
Below are some of the leading contributors to _pyspi_:

<a href="https://github.com/DynamicsAndNeuralSystems/pyspi/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=DynamicsAndNeuralSystems/pyspi" />
</a>

## License 🧾
_pyspi_ is released under the [GNU General Public License](https://www.gnu.org/licenses/gpl-3.0), version 3 or any later version (GPL-3.0-or-later); see [LICENSE.txt](https://github.com/DynamicsAndNeuralSystems/pyspi/blob/main/LICENSE.txt).
