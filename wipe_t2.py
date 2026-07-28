import numpy as np

f = 'models/2048_ntuple_weights.npz'
print("Loading data...")
d = np.load(f, allow_pickle=True)
t1 = d['table6_s1'][()] if d['table6_s1'].shape == () else d['table6_s1']

# copy to memory to release file handle
t1 = t1.copy()
d.close()

print("Saving over file...")
np.savez_compressed(f, table6_s1=t1, table6_s2=t1)

# verify
d = np.load(f, allow_pickle=True)
t1_new = d['table6_s1'][()] if d['table6_s1'].shape == () else d['table6_s1']
t2_new = d['table6_s2'][()] if d['table6_s2'].shape == () else d['table6_s2']

print(f"Verified Equality: {np.array_equal(t1_new, t2_new)}")
print("Wipe complete!")
