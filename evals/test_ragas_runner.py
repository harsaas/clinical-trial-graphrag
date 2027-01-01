import ast
import inspect
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evals import run_ragas


class RagasRunnerTests(unittest.TestCase):
    def test_prompt_matches_ui(self):
        ui_tree = ast.parse((run_ragas.ROOT / "ui" / "app.py").read_text(encoding="utf-8"))
        prompt = next(
            node.value for node in ast.walk(ui_tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "prompt" for target in node.targets)
        )
        function = ast.parse(inspect.getsource(run_ragas.app_prompt))
        eval_prompt = next(node.value for node in ast.walk(function) if isinstance(node, ast.Return))
        class NormalizeNames(ast.NodeTransformer):
            def visit_Name(self, node):
                fields = {"condition": "condition", "meds_list": "medications"}
                if node.id in fields:
                    return ast.Subscript(
                        value=ast.Name(id="case", ctx=ast.Load()),
                        slice=ast.Constant(value=fields[node.id]),
                        ctx=ast.Load(),
                    )
                return node

        prompt = NormalizeNames().visit(prompt)
        self.assertEqual(ast.dump(prompt), ast.dump(eval_prompt))

    def test_reference_cases_match_local_source(self):
        cases = json.loads(run_ragas.CASES_PATH.read_text(encoding="utf-8"))
        chunks = json.loads(run_ragas.LABEL_PATH.read_text(encoding="utf-8"))
        text = " ".join(chunk["text"].lower() for chunk in chunks)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            for medication in case["medications"]:
                self.assertIn(medication.lower(), text)
            self.assertIn("cannot be determined", case["reference"])

    def test_capture_is_from_same_application_call(self):
        class FakeRetriever:
            def __init__(self):
                self.driver = SimpleNamespace(close=lambda: None)

            def search(self, **kwargs):
                return SimpleNamespace(items=[SimpleNamespace(content="exact context")])

        fake = FakeRetriever()
        case = {"condition": "condition", "medications": ["one", "two"]}

        def fake_answer(prompt, top_k):
            self.assertEqual(prompt, run_ragas.app_prompt(case))
            self.assertEqual(top_k, 4)
            run_ragas.hybrid_retriever._get_hybrid_retriever().search(query_text=prompt)
            return "actual answer"

        with patch.object(run_ragas.hybrid_retriever, "_get_hybrid_retriever", return_value=fake):
            with patch.object(run_ragas.hybrid_retriever, "answer_trial_question", side_effect=fake_answer):
                answer, contexts = run_ragas.run_app_answer(case)
        self.assertEqual(answer, "actual answer")
        self.assertEqual(contexts, ["exact context"])


if __name__ == "__main__":
    unittest.main()
