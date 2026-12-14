"""Tests for the Kaggle seam.

These replace the per-module tests that used to monkeypatch ``kaggle_command``
and re-implement CSV parsing: that behaviour now lives in exactly one place, so
it is tested in exactly one place.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from kaggle_portfolio.shared import kaggle_client as kc
from kaggle_portfolio.shared.kaggle_client import (
    CliKaggleClient,
    Competition,
    Dataset,
    FakeKaggleClient,
    KaggleAuthRejected,
    KaggleClient,
    KaggleCommandFailed,
    KaggleFieldMissing,
    Kernel,
    parse_csv,
    strip_noise,
)


class TestOutputParsing:
    def test_strips_the_outdated_api_banner(self):
        raw = "Warning: Looks like you're using an outdated API Version\nref,title\na/b,Hi\n"
        assert parse_csv(raw) == [{"ref": "a/b", "title": "Hi"}]

    def test_strips_the_leaderboard_page_token(self):
        raw = "Next Page Token = ABC\nteamName,score\nalpha,0.9\n"
        assert parse_csv(raw) == [{"teamName": "alpha", "score": "0.9"}]

    def test_strips_absolute_path_noise_lines(self):
        assert strip_noise(
            "/usr/lib/python/site-packages\nref,title\na/b,Hi\n"
        ).startswith("ref,")

    def test_empty_output(self):
        assert parse_csv("") == []
        assert parse_csv("Warning: only noise\n") == []


class TestFieldResolution:
    """The banner-as-header bug is what these make loud."""

    def test_vote_column_spellings_all_resolve(self):
        for column in ("totalVotes", "voteCount", "votes", "vote"):
            row = {"ref": "me/a", "title": "A", column: "7"}
            assert Kernel.from_row(row).total_votes == 7

    def test_missing_required_column_raises_rather_than_yielding_none(self):
        # This is the shape a Warning-banner-as-header produces.
        with pytest.raises(KaggleFieldMissing) as excinfo:
            Kernel.from_row(
                {
                    "Warning: Looks like you're using an outdated API Version": "ref,title"
                }
            )
        assert "kernel ref" in str(excinfo.value)

    def test_competition_deadline_falls_back_to_evaluation_date(self):
        row = {"ref": "c/x", "title": "X", "evaluationDate": "2026-03-01T00:00:00Z"}
        assert Competition.from_row(row).deadline == "2026-03-01T00:00:00Z"

    def test_entered_flag_spellings(self):
        for column in ("userHasEntered", "hasEntered", "entered"):
            assert (
                Competition.from_row({"ref": "c/x", column: "True"}).user_has_entered
                is True
            )

    def test_slug_strips_owner_and_url(self):
        assert Dataset.from_row({"ref": "owner/name"}).slug == "name"
        assert (
            Competition.from_row(
                {"ref": "https://www.kaggle.com/competitions/mm-2026"}
            ).slug
            == "mm-2026"
        )

    def test_private_notebook_placeholder_is_detectable(self):
        assert Kernel.from_row(
            {"ref": "me/a", "title": "[private notebook]", "votes": "0"}
        ).is_private_placeholder


class TestBothAdaptersSatisfyTheInterface:
    @pytest.mark.parametrize("adapter", [CliKaggleClient, FakeKaggleClient])
    def test_every_interface_method_is_implemented(self, adapter):
        missing = [
            name
            for name in dir(KaggleClient)
            if not name.startswith("_") and not hasattr(adapter, name)
        ]
        assert missing == []


class TestPageSizeCapability:
    """One policy, probed once, replacing three incompatible ones."""

    def _client_rejecting_page_size(self, monkeypatch, rows_by_call):
        calls: list[list[str]] = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            if "--page-size" in argv:
                return subprocess.CompletedProcess(
                    argv, 2, "", "error: unrecognized arguments: --page-size"
                )
            return subprocess.CompletedProcess(argv, 0, rows_by_call, "")

        monkeypatch.setattr(kc.subprocess, "run", fake_run)
        client = CliKaggleClient()
        monkeypatch.setattr(client, "_prefix", lambda: ["kaggle"])
        return client, calls

    def test_falls_back_once_then_stops_sending_the_flag(self, monkeypatch):
        rows = "ref,title,votes\n" + "".join(f"me/{i},T{i},1\n" for i in range(3))
        client, calls = self._client_rejecting_page_size(monkeypatch, rows)
        assert len(client.my_kernels()) == 3
        assert client._page_size_ok == {"kernels list": False}
        # Second call must not retry the rejected flag.
        before = len(calls)
        client.my_kernels()
        assert all("--page-size" not in argv for argv in calls[before:])

    def test_probe_is_per_listing_command(self, monkeypatch):
        """kaggle 1.8 takes --page-size on `kernels list` and rejects it on
        `datasets list`; what one listing taught us must not decide the other."""
        calls: list[list[str]] = []
        rows = "ref,title,votes\n" + "".join(f"me/{i},T{i},1\n" for i in range(3))

        def fake_run(argv, **kwargs):
            calls.append(argv)
            if argv[1] == "datasets" and "--page-size" in argv:
                return subprocess.CompletedProcess(
                    argv,
                    2,
                    "",
                    "kaggle: error: unrecognized arguments: --page-size 100",
                )
            return subprocess.CompletedProcess(argv, 0, rows, "")

        monkeypatch.setattr(kc.subprocess, "run", fake_run)
        client = CliKaggleClient()
        monkeypatch.setattr(client, "_prefix", lambda: ["kaggle"])

        assert len(client.my_kernels()) == 3
        assert len(client.my_datasets()) == 3
        assert client._page_size_ok == {"kernels list": True, "datasets list": False}

        before = len(calls)
        client.my_kernels()
        client.my_datasets()
        kernel_calls = [a for a in calls[before:] if a[1] == "kernels"]
        dataset_calls = [a for a in calls[before:] if a[1] == "datasets"]
        assert all("--page-size" in a for a in kernel_calls)
        assert all("--page-size" not in a for a in dataset_calls)

    def test_a_real_failure_still_raises(self, monkeypatch):
        def fake_run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, "", "403 Forbidden")

        monkeypatch.setattr(kc.subprocess, "run", fake_run)
        client = CliKaggleClient(retries=1)
        monkeypatch.setattr(client, "_prefix", lambda: ["kaggle"])
        with pytest.raises(KaggleCommandFailed) as excinfo:
            client.my_kernels()
        assert "403 Forbidden" in str(excinfo.value)
        assert not isinstance(excinfo.value, KaggleAuthRejected)


class TestPushKernel:
    def _client_returning(self, monkeypatch, stdout):
        monkeypatch.setattr(
            kc.subprocess,
            "run",
            lambda argv, **k: subprocess.CompletedProcess(argv, 0, stdout, ""),
        )
        client = CliKaggleClient(retries=1)
        monkeypatch.setattr(client, "_prefix", lambda: ["kaggle"])
        return client

    def test_a_push_error_with_exit_zero_is_a_failure(self, monkeypatch):
        # kaggle 1.8.4 and 2.2.5 both exit 0 here, verbatim from 2026-11-15.
        stdout = (
            "Kernel push error: You must accept this competition's rules before "
            "you'll be able to add it as a datasource: name-that-llm\n"
        )
        outcome = self._client_returning(monkeypatch, stdout).push_kernel(Path("d"))
        assert not outcome.ok
        assert "accept this competition's rules" in outcome.detail

    def test_a_successful_push_is_ok(self, monkeypatch):
        stdout = "Kernel version 3 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/x\n"
        assert self._client_returning(monkeypatch, stdout).push_kernel(Path("d")).ok


class TestAuthRejected:
    """A 401 names the fix; it used to surface as an HTTP status in a traceback."""

    def _client_failing_with(self, monkeypatch, stdout, stderr):
        def fake_run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, stdout, stderr)

        monkeypatch.setattr(kc.subprocess, "run", fake_run)
        client = CliKaggleClient(retries=1)
        monkeypatch.setattr(client, "_prefix", lambda: ["kaggle"])
        return client

    @pytest.mark.parametrize(
        "stdout,stderr",
        [
            # kaggle 1.8.x, verbatim from the 2026-09-21 telemetry run.
            (
                "",
                "401 Client Error: Unauthorized for url: "
                "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels",
            ),
            # kaggle 2.x prints its banner to stdout and exits 1.
            ("Authentication required to call the Kaggle API.\n", ""),
        ],
    )
    def test_a_401_raises_auth_rejected_with_the_rotate_step(
        self, monkeypatch, stdout, stderr
    ):
        client = self._client_failing_with(monkeypatch, stdout, stderr)
        with pytest.raises(KaggleAuthRejected) as excinfo:
            client.my_kernels()
        message = str(excinfo.value)
        assert message.startswith("Kaggle credentials rejected (401) — rotate the key")
        assert "KAGGLE_API_TOKEN" in message
        # The original command and output stay in the message for debugging.
        assert "kernels list --mine" in message

    def test_auth_rejected_is_still_a_command_failure(self, monkeypatch):
        client = self._client_failing_with(monkeypatch, "", "401 Unauthorized")
        with pytest.raises(KaggleCommandFailed):
            client.my_kernels()


class TestEffectsGate:
    """--dry-run is enforced here so no caller can forget it."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda c: c.push_kernel(Path("d")),
            lambda c: c.publish_dataset(Path("d"), "msg"),
            lambda c: c.submit("comp", Path("f.csv"), "msg"),
        ],
    )
    def test_mutating_calls_are_recorded_not_performed(self, monkeypatch, call):
        def explode(*a, **k):
            raise AssertionError("a subprocess ran with effects disabled")

        monkeypatch.setattr(kc.subprocess, "run", explode)
        client = CliKaggleClient(effects=False)
        outcome = call(client)
        assert outcome.ok and outcome.skipped
        assert len(client.skipped_effects) == 1

    def test_download_is_gated_too(self, monkeypatch):
        monkeypatch.setattr(
            kc.subprocess,
            "run",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
        )
        client = CliKaggleClient(effects=False)
        assert client.download_competition("titanic", Path("/tmp/x")) == Path("/tmp/x")
        assert client.skipped_effects == ["download competition titanic"]


class TestCredentials:
    def test_api_token_is_honoured(self, monkeypatch, tmp_path):
        monkeypatch.setenv("KAGGLE_API_TOKEN", '{"username": "u", "key": "k"}')
        monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        state = CliKaggleClient().credentials()
        assert state.credentials.username == "u"
        assert "environment-token" in state.sources

    def test_bare_token_takes_owner_from_kaggle_username(self, monkeypatch, tmp_path):
        # The tokens kaggle.com issues now carry no username; CI still sets
        # KAGGLE_USERNAME, and the owner checks need it.
        monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_abc")
        monkeypatch.setenv("KAGGLE_USERNAME", "owner")
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
        creds = CliKaggleClient().credentials().credentials
        assert (creds.username, creds.key, creds.source) == (
            "owner",
            "KGAT_abc",
            "environment-token",
        )

    def test_env_username_and_key(self, monkeypatch):
        monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
        monkeypatch.setenv("KAGGLE_USERNAME", "u2")
        monkeypatch.setenv("KAGGLE_KEY", "k2")
        state = CliKaggleClient().credentials()
        assert (state.credentials.username, state.credentials.source) == (
            "u2",
            "environment",
        )

    def test_config_file(self, monkeypatch, tmp_path):
        for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
        (tmp_path / "kaggle.json").write_text('{"username": "u3", "key": "k3"}')
        assert CliKaggleClient().credentials().credentials.username == "u3"

    def test_access_token_file_is_honoured(self, monkeypatch, tmp_path):
        # Where the Kaggle CLI keeps the token it issues now, and where
        # AUTH_REJECTED_HINT tells people to put it.
        for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
        (tmp_path / "access_token").write_text("KGAT_file\n")
        state = CliKaggleClient().credentials()
        assert (state.credentials.key, state.credentials.source) == (
            "KGAT_file",
            f"file:{tmp_path / 'access_token'}",
        )

    def test_missing_credentials_reports_an_error(self, monkeypatch, tmp_path):
        for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nope"))
        state = CliKaggleClient().credentials()
        assert not state
        assert "Missing Kaggle credentials file" in state.error

    def test_masking_never_reveals_the_key(self):
        assert kc.Credentials("u", "abcdefghijkl", "x").masked() == "abcd…ijkl"


class TestCliDiscovery:
    """CLI discovery lives here now; these are ported from the deleted kaggle_utils suite."""

    def test_discovers_a_binary_sitting_next_to_the_interpreter(
        self, tmp_path, monkeypatch
    ):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        python_path = bin_dir / "python"
        python_path.write_text("", encoding="utf-8")
        kaggle_path = bin_dir / "kaggle"
        kaggle_path.write_text("#!/bin/sh\n", encoding="utf-8")
        kaggle_path.chmod(0o755)

        monkeypatch.delenv("KAGGLE_CLI_BIN", raising=False)
        monkeypatch.setattr(kc.shutil, "which", lambda _: None)
        monkeypatch.setattr(kc.sys, "executable", str(python_path))

        assert CliKaggleClient._cli_path() == str(kaggle_path)

    def test_honours_the_binary_override(self, tmp_path, monkeypatch):
        override = tmp_path / "my-kaggle"
        override.write_text("#!/bin/sh\n", encoding="utf-8")
        override.chmod(0o755)
        monkeypatch.setenv("KAGGLE_CLI_BIN", str(override))
        assert CliKaggleClient._cli_path() == str(override)

    @pytest.mark.parametrize(
        "boom",
        [
            ModuleNotFoundError("No module named 'kaggle'"),
            # kaggle 1.x touches credentials at import time and can raise OSError.
            OSError("Could not find kaggle.json. Make sure it's located in ..."),
        ],
    )
    def test_a_missing_or_broken_kaggle_package_is_not_fatal(self, monkeypatch, boom):
        import importlib.util

        def raise_it(_name):
            raise boom

        monkeypatch.setattr(CliKaggleClient, "_cli_path", staticmethod(lambda: None))
        monkeypatch.setattr(importlib.util, "find_spec", raise_it)

        assert CliKaggleClient()._prefix() == ["kaggle"]
        assert CliKaggleClient().available() is False

    def test_falls_back_to_the_python_module(self, monkeypatch):
        monkeypatch.setattr(CliKaggleClient, "_cli_path", staticmethod(lambda: None))
        monkeypatch.setattr(
            CliKaggleClient, "_cli_module_available", staticmethod(lambda: True)
        )
        assert CliKaggleClient()._prefix()[1:] == ["-m", "kaggle.cli"]

    def test_falls_back_to_the_bare_name(self, monkeypatch):
        monkeypatch.setattr(CliKaggleClient, "_cli_path", staticmethod(lambda: None))
        monkeypatch.setattr(
            CliKaggleClient, "_cli_module_available", staticmethod(lambda: False)
        )
        assert CliKaggleClient()._prefix() == ["kaggle"]
        assert CliKaggleClient().available() is False


class TestFake:
    def test_seeding_from_real_shaped_csv(self):
        client = FakeKaggleClient.from_csv(
            kernels="Warning: outdated\nref,title,totalVotes\nme/a,A,3\n"
        )
        assert [(k.slug, k.total_votes) for k in client.my_kernels()] == [("a", 3)]

    def test_owner_filter_is_case_insensitive(self):
        client = FakeKaggleClient(datasets=[Dataset.from_row({"ref": "Me/a"})])
        assert len(client.datasets_owned_by("me")) == 1

    def test_records_mutating_calls(self):
        client = FakeKaggleClient()
        client.push_kernel(Path("d"))
        client.submit("c", Path("f"), "m")
        assert [name for name, _ in client.calls] == ["push_kernel", "submit"]

    def test_an_explicitly_empty_credential_state_is_preserved(self):
        state = kc.CredentialState(None, [], "nope")
        assert FakeKaggleClient(credentials_state=state).credentials() is state


def _dataset_folder(root: Path, *, built: bool) -> Path:
    folder = root / "ds"
    folder.mkdir()
    (folder / "dataset-metadata.json").write_text(
        '{"id": "me/ds", "resources": [{"path": "data.csv"}]}',
        encoding="utf-8",
    )
    if built:
        (folder / "data.csv").write_text("a\n1\n", encoding="utf-8")
    return folder


class TestIncompleteDatasetsAreNeverPublished:
    """CSVs are build output, so a fresh clone has metadata without data."""

    def test_missing_dataset_files_lists_declared_but_absent_paths(self, tmp_path):
        assert kc.missing_dataset_files(_dataset_folder(tmp_path, built=False)) == [
            "data.csv"
        ]

    def test_a_built_folder_has_nothing_missing(self, tmp_path):
        assert kc.missing_dataset_files(_dataset_folder(tmp_path, built=True)) == []

    def test_cli_refuses_before_any_subprocess(self, tmp_path, monkeypatch):
        def explode(*a, **k):
            raise AssertionError("tried to upload an incomplete dataset")

        monkeypatch.setattr(kc.subprocess, "run", explode)
        outcome = CliKaggleClient().publish_dataset(
            _dataset_folder(tmp_path, built=False), "msg"
        )
        assert not outcome.ok
        assert "build-datasets" in outcome.detail

    def test_cli_refuses_even_in_dry_run(self, tmp_path):
        outcome = CliKaggleClient(effects=False).publish_dataset(
            _dataset_folder(tmp_path, built=False), "msg"
        )
        assert not outcome.ok and not outcome.skipped

    def test_fake_refuses_the_same_way(self, tmp_path):
        client = FakeKaggleClient()
        outcome = client.publish_dataset(_dataset_folder(tmp_path, built=False), "m")
        assert not outcome.ok
        assert [name for name, _ in client.calls] == ["publish_dataset"]

    def test_fake_publishes_a_built_folder(self, tmp_path):
        outcome = FakeKaggleClient().publish_dataset(
            _dataset_folder(tmp_path, built=True), "m"
        )
        assert outcome.ok


class TestNewDatasetVisibility:
    """`datasets create` makes a private dataset unless told --public."""

    @pytest.mark.parametrize(
        ("is_private", "expect_public"),
        [(False, True), (True, False), (None, False)],
    )
    def test_create_follows_metadata_is_private(
        self, tmp_path, monkeypatch, is_private, expect_public
    ):
        folder = _dataset_folder(tmp_path, built=True)
        meta = json.loads((folder / "dataset-metadata.json").read_text())
        if is_private is not None:
            meta["isPrivate"] = is_private
        (folder / "dataset-metadata.json").write_text(json.dumps(meta))
        calls = []

        def fake_run(argv, **_):
            calls.append(argv)
            # `version` fails (no such dataset yet), so the client falls back to create.
            code = 1 if "version" in argv else 0
            return subprocess.CompletedProcess(argv, code, "", "")

        monkeypatch.setattr(kc.subprocess, "run", fake_run)
        assert CliKaggleClient().publish_dataset(folder, "m").ok
        create = next(argv for argv in calls if "create" in argv)
        assert ("--public" in create) is expect_public
