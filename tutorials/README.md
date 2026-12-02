# tutorials

Step-by-step notebooks, committed with their outputs.

| Notebook | What it shows | Runtime |
|:---------|:--------------|:--------|
| [`pyspi_tutorial.ipynb`](pyspi_tutorial.ipynb) | The 3.0 API: load data, run a `Calculator`, read the results and their quality codes, and budget the cost | seconds |
| [`case_study_basicmotions.ipynb`](case_study_basicmotions.ipynb) | Which SPIs tell smartwatch activities apart? | about 1 min |
| [`case_study_eeg_scp1.ipynb`](case_study_eeg_scp1.ipynb) | Which SPIs tell two EEG states apart? | about 11 min |
| [`case_study_fmri_rest_film.ipynb`](case_study_fmri_rest_film.ipynb) | Which SPIs tell watching a film from resting, in fMRI? | about 7 min |

## Which SPI should I use?

The three case studies answer this question for a classification problem, the highly comparative way.
Rather than choosing an SPI in advance, each one computes 207 SPIs (the bundled `benchmarked_p90` set) for every sample, scores every SPI by the cross-validated accuracy of a linear SVM against a label-shuffled null, and then interprets the winners: which SPIs and families separate the classes, whether the winners are one idea or several, and what the best SPI's values show.

They follow the three classification case studies of the pyspi paper ([free to read](https://rdcu.be/dn3JB), or the [arXiv preprint](https://arxiv.org/abs/2201.11941)), download their public data themselves, and are written to be copied as templates for your own data.
Runtimes are for a 2021 laptop (Apple M1 Pro, 10 cores), including downloads.

The case studies download their data into `tutorials/data/` (not tracked) and cache their results there, so a second run takes seconds.
They need matplotlib and ipykernel: `pip install "pyspi[tutorials]"`.

pyspi itself has no plotting dependency: `calc.to_frame()` gives long-form results that go straight into whatever you already use.
