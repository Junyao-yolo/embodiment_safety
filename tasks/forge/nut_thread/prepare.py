"""Verify the public numeric features and pack arrays in source episode order."""
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[3] / "outputs/datasets/forge/nut_thread/public200"
selection = json.loads((root/"selection.json").read_text())
info = json.loads((root/"meta/info.json").read_text())
source50 = json.loads((root.parent/"demos50/selection.json").read_text())
original = [e["episode_index"] for e in source50["train"] + source50["validation"]]
train, val = selection["train"], selection["validation"]
rows = train + val
ids = [e["episode_index"] for e in rows]
assert ids[:50] == original and len(train) == 200 and len(val) == 20 and len(set(ids)) == 220
assert selection["task_index"] == 2 and selection["prompt"] == "thread the nut onto the bolt"
features = {k:v for k,v in info["features"].items() if v["dtype"] != "video"}
features_by_ep = {k:[] for k in ("state", "ft", "ft_noisy", "actions")}
for ep in rows:
    i, size = ep["episode_index"], ep["length"]
    assert size == 449 and ep["tasks"] == [selection["prompt"]]
    p = root / info["data_path"].format(episode_chunk=i//info["chunks_size"], episode_index=i)
    table = pq.read_table(p)
    assert set(table.column_names) == set(features) and table.num_rows == size
    for k in table.column_names:
        col = table[k].combine_chunks()
        assert col.null_count == 0
        if k in features_by_ep:
            assert pa.types.is_fixed_size_list(col.type) and col.type.value_type == pa.float32()
            assert col.type.list_size == features[k]["shape"][0] and col.values.null_count == 0
            a = col.values.to_numpy().reshape(size, col.type.list_size)
            assert np.isfinite(a).all()
            features_by_ep[k].append(a)
        else:
            assert col.type == pa.from_numpy_dtype(features[k]["dtype"])
    frame = np.arange(size)
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), frame)
    np.testing.assert_allclose(table["timestamp"].to_numpy(), frame / info["fps"], rtol=0, atol=2e-6)
    assert np.all(table["episode_index"].to_numpy()==i) and np.all(table["task_index"].to_numpy()==2)
    assert np.all(np.diff(table["index"].to_numpy())==1)
for key, arrays in features_by_ep.items():
    np.save(root / f"{key}.npy", np.stack(arrays))
report = dict(task=selection["task"], revision=selection["revision"], task_index=2, fps=info["fps"],
              train_episodes=200, validation_episodes=20, train_frames=200*449, validation_frames=20*449,
              retained_original=50, added_train=150, features=features,
              video_features_available=False, train_ids=ids[:200], validation_ids=ids[200:])
(root/"numeric_features.json").write_text(json.dumps(report, indent=2))
print("Validated 200 training and 20 validation episodes against", selection["revision"])
