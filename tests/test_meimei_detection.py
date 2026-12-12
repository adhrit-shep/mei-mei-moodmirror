from unittest.mock import patch

import numpy as np
import pytest

from meimei import HSEMOTION_LABELS, MeimeiReactionApp


class FaceDetector:
    def detectMultiScale(self, *args, **kwargs):
        return [(20, 20, 50, 50)]


class EmotionModel:
    def __init__(self, scores):
        self.scores = scores

    def predict_emotions(self, face, logits=False):
        return "ignored", self.scores


@pytest.mark.parametrize(
    ("score_index", "expected_expression"),
    list(enumerate(HSEMOTION_LABELS)),
)
def test_hsemotion_detects_each_supported_expression(score_index, expected_expression):
    scores = [0.01] * len(HSEMOTION_LABELS)
    scores[score_index] = 0.94
    app = MeimeiReactionApp.__new__(MeimeiReactionApp)
    app.face_detector = FaceDetector()
    app.emotion_model = EmotionModel(scores)
    app.emotion_model_attempted = True
    app.deepface = None
    app.detection_warning = None

    with patch("meimei.HSEmotionRecognizer", return_value=app.emotion_model):
        result = app.detect_expression(np.zeros((100, 100, 3), dtype=np.uint8))

    assert result == (expected_expression, 94)
