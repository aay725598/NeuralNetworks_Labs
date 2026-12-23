import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd


class OpenSMILE:
    def __init__(self, root_dir, config_path, verbose=True):
        self.opensmile_dir = os.path.expanduser(str(root_dir))
        self.opensmile_conf = str(config_path)
        self.feature_names = None
        self.verbose = verbose
        self.verify_dependencies()

    def verify_dependencies(self):
        """Make sure we can find external dependencies, the executables ffmpeg and
        openSMILE."""
        if not os.path.exists(self.opensmile_dir):
            raise Exception(f"Can't find openSMILE home {self.opensmile_dir}")
        if not os.path.exists(self.opensmile_conf):
            raise Exception(f"Can't find openSMILE config {self.opensmile_conf}")

        try:
            command = "ffmpeg -version"
            output = subprocess.check_output(
                command, shell=True, stderr=subprocess.STDOUT
            )
        except subprocess.CalledProcessError:
            raise Exception("Can't find ffmpeg executable")
        else:
            m = re.search(b"ffmpeg version (.*) Copyright", output, re.MULTILINE)
            if m and self.verbose:
                ffmpeg_version = m.group(1)
                print("ffmpeg version ", ffmpeg_version)

        try:
            command = (
                os.path.join(
                    self.opensmile_dir, "bin", "Win32", "SMILExtract_Release.exe"
                )
                + " -h"
            )
            output = subprocess.check_output(
                command, shell=True, stderr=subprocess.STDOUT
            )
        except subprocess.CalledProcessError:
            raise Exception("Can't find SMILExtract executable")
        else:
            m = re.search(b"openSMILE version (.*)", output, re.MULTILINE)
            if m and self.verbose:
                opensmile_version = m.group(1)
                print("openSMILE version ", opensmile_version)

    def process(self, wav_path):
        """Extract one feature vector from one WAV file.

        OpenSMILE configurations produce a CSV with one (functional) row or,
        for some configurations, one row per frame. In the latter case the
        rows are averaged, so the result is always one vector per file.
        A unique temporary CSV is used so that extraction can run in parallel.
        """
        temp_dir = tempfile.mkdtemp(prefix="opensmile_")
        features_file = os.path.join(temp_dir, "features.csv")
        try:
            executable = os.path.join(
                self.opensmile_dir, "bin", "Win32", "SMILExtract_Release.exe"
            )
            command = [
                executable,
                "-I",
                str(wav_path),
                "-C",
                self.opensmile_conf,
                "--csvoutput",
                features_file,
            ]
            subprocess.check_output(command, stderr=subprocess.STDOUT)

            features = pd.read_csv(features_file, sep=";", index_col=None)
            if features.shape[0] == 0:
                raise ValueError(f"OpenSMILE returned no features for {wav_path}")

            for column in ("name", "frameTime"):
                if column in features.columns:
                    features.drop(column, axis=1, inplace=True)

            if features.shape[0] > 1:
                features = features.mean(axis=0).to_frame().T

            if self.feature_names is None:
                self.feature_names = list(features.columns)

            vector = np.transpose(features.values[0])
            return np.asarray(vector, dtype=np.float32)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
