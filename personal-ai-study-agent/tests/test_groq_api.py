from datetime import date
import json
import os
import unittest
from unittest.mock import patch

import httpx

from groq_api import GroqError, probe_groq_embeddings
from openai_api import get_answer_text, request_json
from pdf_study import Document, Passage, PdfStudyError, answer_from_pdf, semantic_search
from local_model import EMBEDDING_DIMENSIONS, EMBEDDING_URL
from study_agent import complete_turn
from study_research import ResearchError, research_web
from study_workflow import choose_route


def completion(message, reason="stop"):
    return {"choices": [{"message": message, "finish_reason": reason}]}


class GroqTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"STUDY_AI_PROVIDER": "groq", "GROQ_API_KEY": "", "GROQ_MODEL": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_existing_local_dispatch_is_unchanged(self):
        with patch.dict(os.environ, {"STUDY_AI_PROVIDER": "local"}), patch("openai_api.request_local") as local:
            request_json("embeddings", {"input": ["notes"]}, "")
        local.assert_called_once_with("embeddings", {"input": ["notes"]})

    def test_hybrid_uses_local_vectors_and_sends_only_retrieved_passages_to_groq(self):
        passages = [
            Passage(1, 1, "A primary key identifies a row."),
            *[Passage(number, number, f"Unrelated passage {number}") for number in range(2, 6)],
        ]
        document = Document("notes.pdf", passages, [[1, 0]] * 5, "nomic-embed-text-v1_5", 2)
        axis = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
        vectors = {"data": [{"index": index, "embedding": axis} for index in range(5)]}
        query = {"data": [{"index": 0, "embedding": axis}]}
        answer = {"has_evidence": True, "answer": passages[0].text,
                  "citations": [{"passage_id": 1, "quote": passages[0].text}]}
        with patch.dict(os.environ, {"STUDY_AI_PROVIDER": "hybrid"}), patch(
            "local_model.post_json", side_effect=[vectors, query],
        ) as local, patch("groq_api.post_groq", return_value=completion({"content": json.dumps(answer)})) as cloud:
            self.assertEqual(answer_from_pdf(document, "What is a primary key?", "", "old"),
                             (passages[0].text, [(1, passages[0].text)]))
        self.assertEqual(document.vector_model, "all-minilm")
        self.assertEqual(document.vector_dimensions, EMBEDDING_DIMENSIONS)
        self.assertEqual(local.call_count, 2)
        self.assertTrue(all(call.args[0] == EMBEDDING_URL + "/v1/embeddings" for call in local.call_args_list))
        cloud.assert_called_once()
        self.assertEqual(cloud.call_args.args[0], "chat/completions")
        self.assertNotIn(passages[-1].text, repr(cloud.call_args))

    def test_chat_uses_groq_model_and_handles_null_tool_calls(self):
        with patch("groq_api.post_groq", return_value=completion({"content": "A row key.", "tool_calls": None})) as post:
            result, _, _ = complete_turn([{"role": "user", "content": "What is a primary key?"}], "", "old")
        self.assertEqual(get_answer_text(result), "A row key.")
        self.assertEqual(post.call_args.args[1]["model"], "openai/gpt-oss-20b")
        self.assertNotIn("include", post.call_args.args[1])

    def test_calculator_round_trip_retains_tool_id(self):
        call = {"id": "calc_1", "function": {
            "name": "calculate", "arguments": json.dumps({"operation": "multiply", "left": 19, "right": 23}),
        }}
        replies = [completion({"tool_calls": [call]}, "tool_calls"), completion({"content": "437"})]
        with patch("groq_api.post_groq", side_effect=replies) as post:
            result, _, _ = complete_turn([{"role": "user", "content": "Multiply 19 by 23"}], "", "old", report_tool=lambda _: None)
        self.assertEqual(get_answer_text(result), "437")
        tool = post.call_args.args[1]["messages"][-1]
        self.assertEqual((tool["role"], tool["tool_call_id"], json.loads(tool["content"])), ("tool", "calc_1", {"result": 437}))

    def test_workflow_structured_schema_is_forwarded_without_tools(self):
        response = completion({"content": json.dumps({"route": "pdf", "argument": "Find the key"})})
        with patch("groq_api.post_groq", return_value=response) as post:
            self.assertEqual(choose_route("Find the key in my PDF", "", "old", date(2026, 12, 22)), ("pdf", "Find the key"))
        payload = post.call_args.args[1]
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        self.assertNotIn("tools", payload)

    def test_missing_key_prevents_network_request(self):
        with patch("groq_api.Groq") as client:
            with self.assertRaisesRegex(GroqError, "GROQ_API_KEY"):
                request_json("responses", {"instructions": "Tutor", "input": "Hello", "max_output_tokens": 50}, "")
        client.assert_not_called()

    def test_provider_error_does_not_echo_response_body(self):
        def deny(request):
            self.assertEqual(str(request.url), "https://api.groq.com/openai/v1/embeddings")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture-only")
            return httpx.Response(403, json={"error": {"message": "Private provider details"}})

        client = httpx.Client(transport=httpx.MockTransport(deny))
        with patch.dict(os.environ, {"GROQ_API_KEY": "fixture-only"}), patch(
            "groq_api.DefaultHttpxClient", return_value=client,
        ):
            with self.assertRaisesRegex(GroqError, r"HTTP 403\)\.$"):
                probe_groq_embeddings()

    def test_cloudflare_denial_is_distinct_from_groq_permissions_errors(self):
        client = httpx.Client(transport=httpx.MockTransport(
            lambda _: httpx.Response(403, text="error code: 1010\n"),
        ))
        with patch.dict(os.environ, {"GROQ_API_KEY": "fixture-only"}), patch(
            "groq_api.DefaultHttpxClient", return_value=client,
        ):
            with self.assertRaisesRegex(GroqError, "Cloudflare blocked .* error 1010"):
                probe_groq_embeddings()

    def test_embedding_probe_validates_dimensions_and_uses_task_prefixes(self):
        response = {"data": [{"index": 1, "embedding": [1, 2]}, {"index": 0, "embedding": [2, 1]}]}
        with patch("groq_api.post_groq", return_value=response) as post:
            self.assertEqual(probe_groq_embeddings(), 2)
        payload = post.call_args.args[1]
        self.assertEqual(payload["model"], "nomic-embed-text-v1_5")
        self.assertTrue(payload["input"][0].startswith("search_document: "))
        self.assertTrue(payload["input"][1].startswith("search_query: "))

    def test_groq_is_the_default_cloud_provider(self):
        with patch.dict(os.environ, {"STUDY_AI_PROVIDER": ""}):
            with self.assertRaisesRegex(GroqError, "GROQ_API_KEY"):
                request_json("responses", {"instructions": "Tutor", "input": "Hello", "max_output_tokens": 50}, "")

    def test_pdf_probe_fails_before_sending_notes(self):
        document = Document("notes.pdf", [Passage(1, 1, "Private notes")])
        with patch("groq_api.post_groq") as send:
            send.side_effect = GroqError("Nomic access is unavailable")
            with self.assertRaisesRegex(GroqError, "Nomic access"):
                semantic_search(document, "Study question", "")
        send.assert_called_once()
        self.assertNotIn("Private notes", repr(send.call_args))
        self.assertIsNone(document.vectors)

    def test_pdf_rebuilds_local_vectors_and_checks_groq_dimensions(self):
        passage = Passage(1, 1, "A primary key identifies a row.")
        document = Document("notes.pdf", [passage], [[1.0]], "all-minilm", 1)
        pair = {"data": [{"index": 0, "embedding": [2, 1]}, {"index": 1, "embedding": [1, 2]}]}
        single = {"data": [{"index": 0, "embedding": [2, 1]}]}
        wrong = {"data": [{"index": 0, "embedding": [1]}]}
        with patch("groq_api.post_groq", side_effect=[pair, single, single, wrong]) as send:
            self.assertEqual(semantic_search(document, "What is a key?", ""), [passage])
            with self.assertRaisesRegex(PdfStudyError, "usable embeddings"):
                semantic_search(document, "A second question", "")
        self.assertEqual(document.vector_dimensions, 2)
        self.assertEqual(send.call_args_list[1].args[1]["input"], ["search_document: " + passage.text])
        self.assertEqual(send.call_args_list[2].args[1]["input"], ["search_query: What is a key?"])
        self.assertEqual(send.call_count, 4)

    def test_pdf_uses_verified_nomic_alias_after_first_model_404(self):
        passage = Passage(1, 1, "A primary key identifies a row.")
        document = Document("notes.pdf", [passage])
        pair = {"data": [{"index": 0, "embedding": [2, 1]}, {"index": 1, "embedding": [1, 2]}]}
        single = {"data": [{"index": 0, "embedding": [2, 1]}]}
        with patch("groq_api.post_groq", side_effect=[
            GroqError("Model unavailable", status_code=404), pair, single, single, single,
        ]) as send:
            self.assertEqual(semantic_search(document, "What is a key?", ""), [passage])
            self.assertEqual(semantic_search(document, "Identify a row.", ""), [passage])
        self.assertEqual(document.vector_model, "nomic-embed-text-v1.5")
        self.assertEqual([call.args[1]["model"] for call in send.call_args_list],
                         ["nomic-embed-text-v1_5"] + ["nomic-embed-text-v1.5"] * 4)

    def test_both_model_404s_leave_pdf_content_unsent(self):
        document = Document("notes.pdf", [Passage(1, 1, "Private notes")])
        with patch("groq_api.post_groq", side_effect=GroqError("Not found", status_code=404)) as send:
            with self.assertRaisesRegex(GroqError, "both documented Nomic model IDs"):
                semantic_search(document, "Study question", "")
        self.assertEqual(send.call_count, 2)
        self.assertNotIn("Private notes", repr(send.call_args_list))
        self.assertIsNone(document.vectors)

    def test_research_uses_a_groq_browser_tool_and_provider_urls(self):
        source = {"title": "Database manual", "url": "https://example.org/db"}
        response = completion({"content": "A key identifies a row. https://example.org/unsupported",
                               "executed_tools": [{"type": "browser_search", "browser_results": [source]}]})
        with patch("groq_api.post_groq", return_value=response) as send:
            web = research_web("What is a primary key?", "", "old")
        self.assertEqual(send.call_args.args[1]["tools"], [{"type": "browser_search"}])
        self.assertEqual([item.url for item in web.sources], [source["url"]])
        self.assertEqual(web.render(), "A key identifies a row.")

    def test_research_rejects_urls_only_supplied_by_the_model(self):
        with patch("groq_api.post_groq", return_value=completion({"content": "Visit https://example.org."})):
            with self.assertRaisesRegex(ResearchError, "no usable source URLs"):
                research_web("Find sources.", "", "old")
