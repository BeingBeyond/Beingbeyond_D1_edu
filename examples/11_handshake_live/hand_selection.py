"""Track one right hand across MediaPipe multi-hand detections."""
import math


class HandSelector:
    def __init__(self):
        self.target = None
        self.missing_frames = 0

    def select(self, result, label, allow_reselection):
        landmarks = result.multi_hand_landmarks or []
        handedness = result.multi_handedness or []
        candidates = []
        for index, (hand, classification) in enumerate(zip(landmarks, handedness)):
            if not classification.classification or classification.classification[0].label != label:
                continue
            xs = [point.x for point in hand.landmark]
            ys = [point.y for point in hand.landmark]
            area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
            wrist = (hand.landmark[0].x, hand.landmark[0].y)
            candidates.append((index, wrist, area))

        selected = None
        acquired = False
        if self.target is None and candidates and allow_reselection:
            selected = max(candidates, key=lambda item: item[2])
            acquired = True
        elif self.target is not None:
            old_wrist, old_area = self.target
            distance = lambda item: math.hypot(item[1][0] - old_wrist[0], item[1][1] - old_wrist[1])
            nearby = [item for item in candidates
                      if distance(item) < max(0.12, 1.2 * math.sqrt(old_area))
                      and 0.25 < item[2] / max(old_area, 1e-8) < 4.0]
            if nearby:
                selected = min(nearby, key=distance)

        if selected is not None:
            self.target = (selected[1], selected[2])
            self.missing_frames = 0
            return selected[0], acquired
        if self.target is not None and allow_reselection:
            self.missing_frames += 1
            if self.missing_frames >= 3:
                self.target = None
                self.missing_frames = 0
        return None, False
