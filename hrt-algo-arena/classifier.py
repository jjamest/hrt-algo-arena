"""Headline sentiment classifier: negative / neutral / positive.

Template drift effects (see model.py; measured on main-sector headlines only, in units
of session volatility) cluster into three levels: negative, ~0 and positive.
Per-template estimates are noisy (rare templates have ~400 samples), so
we label templates by clustering their effects, then train a word-level classifier so
templates sharing an event type ("delays product launch in ___ segment") share
strength. Each headline's effect becomes its expected class mean.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

import model
import sessions

CLASSES = ("negative", "neutral", "positive")


class HeadlineClassifier:
    def fit(
        self, session_ids=None, C: float = 1.0, n_classes: int = 3
    ) -> "HeadlineClassifier":
        effects = model.fit_effects(session_ids, shrink=0.0)
        self.templates = effects.index.to_numpy()

        # Label templates by 1-D k-means on their effect, ordered neg < neu < pos.
        km = KMeans(n_clusters=n_classes, n_init=10, random_state=0).fit(effects.to_numpy()[:, None])
        order = np.argsort(km.cluster_centers_.ravel())
        labels = np.argsort(order)[km.labels_]

        self.vec = CountVectorizer(ngram_range=(1, 2), binary=True)
        X = self.vec.fit_transform(self.templates)
        self.clf = LogisticRegression(C=C, max_iter=2000).fit(X, labels)

        # Class means from the (noisy) effects, weighted by the classifier's own probabilities.
        proba = self.clf.predict_proba(X)
        self.class_means = (proba * effects.to_numpy()[:, None]).sum(0) / proba.sum(0)
        self.names = CLASSES if n_classes == 3 else tuple(f"c{i}" for i in range(n_classes))
        self.labels = pd.Series(np.array(self.names)[labels], index=self.templates)
        self.effects = effects
        return self

    def predict_proba(self, headlines) -> np.ndarray:
        tmpls = [model.template(h) for h in headlines]
        return self.clf.predict_proba(self.vec.transform(tmpls))

    def predict(self, headlines) -> list[str]:
        return [self.names[i] for i in self.predict_proba(headlines).argmax(1)]

    def effect_table(self) -> pd.Series:
        """Expected drift per template under the classifier (soft class mean)."""
        proba = self.clf.predict_proba(self.vec.transform(self.templates))
        return pd.Series(proba @ self.class_means, index=self.templates)


if __name__ == "__main__":
    df = sessions.get_ins_data()
    a, b = model.halves()

    for train, test in ((a, b), (b, a)):
        hc = HeadlineClassifier().fit(train)
        sub = df.loc[np.sort(test)]
        raw = model.held_out_sharpe(model.make_predictor(model.fit_effects(train), vol_power=-1), sub)
        cls = model.held_out_sharpe(model.make_predictor(hc.effect_table(), vol_power=-1), sub)
        print(f"held-out Sharpe  per-template: {raw:.2f}   classifier: {cls:.2f}")

    hc = HeadlineClassifier().fit()
    print("\nclass means (x session vol):", dict(zip(hc.names, hc.class_means.round(2))))
    print(hc.labels.value_counts().to_string())
    pred = pd.Series(hc.predict(hc.templates), index=hc.templates)
    flips = pred[pred != hc.labels]
    print(f"\ntemplates where classifier overrides k-means label: {len(flips)}")
    for t in flips.index:
        print(f"  {hc.effects[t]:+6.2f}vol  {hc.labels[t]:>8} -> {flips[t]:<8}  {t}")
