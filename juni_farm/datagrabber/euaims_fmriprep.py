"""Provide a datagrabber for the fMRIPrep derivatives of EU-AIMS (LEAP)."""

# Authors: Federico Raimondo <f.raimondo@fz-juelich.de>
# License: AGPL

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator

from junifer.api.decorators import register_datagrabber
from junifer.datagrabber import (
    ConfoundsFormat,
    DataType,
    PatternDataGrabber,
)
from junifer.typing import DataGrabberPatterns
from junifer.utils import ensure_list


__all__ = ["EUAIMSfMRIPrep"]


_types = Literal[
    DataType.BOLD,
    DataType.T1w,
    DataType.VBM_CSF,
    DataType.VBM_GM,
    DataType.VBM_WM,
    DataType.Warp,
]

_anat_spaces = Literal["native", "MNI152NLin2009cAsym"]


@register_datagrabber
class EUAIMSfMRIPrep(PatternDataGrabber):
    """Concrete implementation for the fMRIPrep derivatives of EU-AIMS.

    The resting-state BOLD of each session was preprocessed independently
    with fMRIPrep 25.1.4 and is only available in MNI152NLin2009cAsym
    (2 mm). The anatomical data of each session is available in native space
    and in MNI152NLin2009cAsym (2 mm), with the warps between them, so the
    BOLD can be warped to native space. The TR differs across sessions, so it
    should be read from the NIfTI header.

    Parameters
    ----------
    types : {"BOLD", "T1w", "VBM_CSF", "VBM_GM", "VBM_WM", "Warp"} or \
            list of the options, optional
        The data type(s) to grab.
    datadir : pathlib.Path, optional
        The path of the fMRIPrep derivatives
        (default "/data/project/autism_fc/bids/derivatives/fmriprep25.1.4").
    anat_space : {"native", "MNI152NLin2009cAsym"}, optional
        The space of the anatomical data (T1w, VBM_CSF, VBM_GM and VBM_WM).
        The BOLD is always in MNI152NLin2009cAsym
        (default "MNI152NLin2009cAsym").

    """

    types: Annotated[_types | list[_types], BeforeValidator(ensure_list)] = [  # noqa: RUF012
        DataType.BOLD,
        DataType.T1w,
        DataType.VBM_CSF,
        DataType.VBM_GM,
        DataType.VBM_WM,
        DataType.Warp,
    ]
    datadir: Path = Path(
        "/data/project/autism_fc/bids/derivatives/fmriprep25.1.4"
    )
    anat_space: _anat_spaces = "MNI152NLin2009cAsym"
    patterns: DataGrabberPatterns = {  # noqa: RUF012
        "BOLD": {
            "pattern": (
                "sub-{subject}/ses-{session}/func/sub-{subject}_"
                "ses-{session}_task-rest_"
                "space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
            ),
            "space": "MNI152NLin2009cAsym",
            "mask": {
                "pattern": (
                    "sub-{subject}/ses-{session}/func/sub-{subject}_"
                    "ses-{session}_task-rest_"
                    "space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz"
                ),
                "space": "MNI152NLin2009cAsym",
            },
            "confounds": {
                "pattern": (
                    "sub-{subject}/ses-{session}/func/sub-{subject}_"
                    "ses-{session}_task-rest_desc-confounds_timeseries.tsv"
                ),
                "format": "fmriprep",
            },
            "reference": {
                "pattern": (
                    "sub-{subject}/ses-{session}/func/sub-{subject}_"
                    "ses-{session}_task-rest_"
                    "space-MNI152NLin2009cAsym_res-2_boldref.nii.gz"
                ),
            },
            "prewarp_space": "native",
        },
        "T1w": {
            "pattern": (
                "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                "ses-{session}_{anat_space}desc-preproc_T1w.nii.gz"
            ),
            "mask": {
                "pattern": (
                    "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                    "ses-{session}_{anat_space}desc-brain_mask.nii.gz"
                ),
            },
        },
        "VBM_CSF": {
            "pattern": (
                "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                "ses-{session}_{anat_space}label-CSF_probseg.nii.gz"
            ),
        },
        "VBM_GM": {
            "pattern": (
                "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                "ses-{session}_{anat_space}label-GM_probseg.nii.gz"
            ),
        },
        "VBM_WM": {
            "pattern": (
                "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                "ses-{session}_{anat_space}label-WM_probseg.nii.gz"
            ),
        },
        "Warp": [
            {
                "pattern": (
                    "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                    "ses-{session}_"
                    "from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5"
                ),
                "src": "MNI152NLin2009cAsym",
                "dst": "native",
                "warper": "ants",
            },
            {
                "pattern": (
                    "sub-{subject}/ses-{session}/anat/sub-{subject}_"
                    "ses-{session}_"
                    "from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5"
                ),
                "src": "native",
                "dst": "MNI152NLin2009cAsym",
                "warper": "ants",
            },
        ],
    }
    replacements: list[str] = ["subject", "session"]  # noqa: RUF012
    confounds_format: ConfoundsFormat = ConfoundsFormat.FMRIPrep

    def validate_datagrabber_params(self) -> None:
        """Run extra logical validation for datagrabber."""
        # Descriptor of the space in the anatomical file names
        anat_space = (
            ""
            if self.anat_space == "native"
            else "space-MNI152NLin2009cAsym_res-2_"
        )
        for t in ["T1w", "VBM_CSF", "VBM_GM", "VBM_WM"]:
            entries = [self.patterns[t]]
            if "mask" in self.patterns[t]:
                entries.append(self.patterns[t]["mask"])
            for entry in entries:
                entry["pattern"] = entry["pattern"].replace(
                    "{anat_space}", anat_space
                )
                entry["space"] = self.anat_space
        super().validate_datagrabber_params()
