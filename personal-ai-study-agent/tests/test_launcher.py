from contextlib import ExitStack
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import run_docker
import run_local


class LauncherEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.parent = {
            "GROQ_API_KEY": "groq-test-placeholder",
            "OPENAI_API_KEY": "openai-test-placeholder",
            "STUDY_AI_PROVIDER": "groq",
            "STUDY_DATABASE_URL": "postgresql://localhost/study_fixture",
        }
        environment = patch.dict(os.environ, self.parent)
        environment.start()
        self.addCleanup(environment.stop)

    def assert_cloud_keys_absent(self, env):
        self.assertNotIn("GROQ_API_KEY", env)
        self.assertNotIn("OPENAI_API_KEY", env)

    def test_model_server_does_not_receive_cloud_keys(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            process = Mock()
            process.poll.return_value = 0
            with patch.object(run_local, "RUNTIME", Path(directory)), patch(
                "run_local.socket.socket",
            ), patch("run_local.subprocess.Popen", return_value=process) as start:
                run_local.start_server(stack, 18080, Path("fixture.gguf"), "fixture", [])
            self.assert_cloud_keys_absent(start.call_args.kwargs["env"])

    def test_web_launcher_forces_local_mode_and_preserves_database_configuration(self):
        with patch.object(sys, "argv", ["run_local.py", "--web"]), patch(
            "run_local.machine", return_value="AMD64",
        ), patch("run_local.Path.is_file", return_value=True), patch(
            "run_local.start_server", return_value=(Mock(), Path("fixture.log")),
        ), patch("run_local.wait_for_server"), patch("run_local.subprocess.call", return_value=0) as run:
            self.assertEqual(run_local.main(), 0)
        env = run.call_args.kwargs["env"]
        self.assert_cloud_keys_absent(env)
        self.assertEqual(env["STUDY_AI_PROVIDER"], "local")
        self.assertEqual(env["STUDY_DATABASE_URL"], self.parent["STUDY_DATABASE_URL"])
        self.assertEqual(os.environ["GROQ_API_KEY"], self.parent["GROQ_API_KEY"])

    def test_docker_launcher_filters_cloud_keys_for_each_process(self):
        secrets = {"STUDY_DEPLOY_APP_PASSWORD": "test-deployment-secret"}
        with patch.object(sys, "argv", ["run_docker.py", "up"]), patch(
            "run_docker.deployment_passwords", return_value=secrets,
        ), patch("run_docker.subprocess.run", return_value=Mock(returncode=0)) as run:
            self.assertEqual(run_docker.main(), 0)
        self.assertEqual(run.call_count, 3)
        for call in run.call_args_list:
            self.assert_cloud_keys_absent(call.kwargs["env"])
        self.assertEqual(run.call_args.kwargs["env"]["STUDY_DEPLOY_APP_PASSWORD"], secrets["STUDY_DEPLOY_APP_PASSWORD"])

    def test_hybrid_launcher_starts_only_embeddings_and_passes_key_to_app(self):
        with patch.object(sys, "argv", ["run_local.py", "--hybrid", "--web"]), patch(
            "run_local.machine", return_value="AMD64",
        ), patch("run_local.Path.is_file", return_value=True), patch(
            "run_local.start_server", return_value=(Mock(), Path("fixture.log")),
        ) as start, patch("run_local.wait_for_server") as wait, patch(
            "run_local.subprocess.call", return_value=0,
        ) as run:
            self.assertEqual(run_local.main(), 0)
        start.assert_called_once()
        self.assertEqual(start.call_args.args[1:4], (run_local.EMBEDDING_PORT, run_local.EMBEDDING_FILE, "all-minilm"))
        wait.assert_called_once()
        self.assertEqual(wait.call_args.args[0], run_local.EMBEDDING_URL)
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["STUDY_AI_PROVIDER"], "hybrid")
        self.assertEqual(env["GROQ_API_KEY"], self.parent["GROQ_API_KEY"])
        self.assertNotIn("OPENAI_API_KEY", env)

    def test_hybrid_setup_downloads_only_minilm_when_runtime_exists(self):
        with patch("run_local.Path.is_file", return_value=True), patch("run_local.download") as download:
            run_local.setup(hybrid=True)
        download.assert_called_once()
        self.assertEqual(download.call_args.args[0], run_local.EMBEDDING_FILE)
