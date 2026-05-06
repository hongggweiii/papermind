from unittest.mock import patch

import requests

from agents.retriever import MOCK_PAPER_DATA, fetch_papers


def test_fetch_papers_returns_list():
    # fetch_papers should always return a list
    result = fetch_papers("transformers")
    assert isinstance(result, list)


def test_fetch_papers_filters_none_abstracts():
    # Papers with abstract: None must be excluded before returning
    mock_response = {
        "data": [
            {"paperId": "1", "title": "Paper A", "abstract": "Some abstract"},
            {"paperId": "2", "title": "Paper B", "abstract": None},
        ]
    }
    with patch("agents.retriever.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.raise_for_status = lambda: None
        mock_get.return_value.json.return_value = mock_response

        result = fetch_papers("transformers")

    assert len(result) == 1
    assert result[0]["paperId"] == "1"


def test_fetch_papers_falls_back_to_mock_on_error():
    # If the API call fails, the function should return MOCK_PAPER_DATA
    with patch("agents.retriever.requests.get", side_effect=requests.exceptions.RequestException("Network error")):
        result = fetch_papers("transformers")

    assert result == MOCK_PAPER_DATA


def test_mock_paper_data_has_required_keys():
    # Every mock paper must have the keys the Reader depends on
    required_keys = {"paperId", "title", "abstract"}
    for paper in MOCK_PAPER_DATA:
        assert required_keys.issubset(paper.keys())
