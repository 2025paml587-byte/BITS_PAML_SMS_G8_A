# Group 8 - Task 4 Cost & Crossover Calculator (PaySim)
n = 6_362_620      # Total rows
d = 10             # Numeric features
k = 5              # Clusters
P = 4              # Workers
bytes_per_val = 8  # float64

alpha = 1e-3       # 1 ms latency (seconds)
beta = 1e-9        # 1 GB/s inverse bandwidth (s/byte)
gamma = 1e-9       # 1 ns per (point-centroid-feature) op (s/op)

# 4.1 Computation+
ops_total = n * k * d
ops_worker = (n / P) * k * d
t_comp = gamma * ops_worker

# 4.2 Memory & Communication Bytes
m_data = n * d * bytes_per_val
m_agg = P * k * (d + 1) * bytes_per_val
m_bcast = P * k * d * bytes_per_val
m_comm = m_agg + m_bcast
comm_ratio_pct = (m_comm / m_data) * 100

# 4.3 Alpha-Beta Model & Combiner Reduction
t_comm = 2 * alpha + beta * m_comm
no_combiner_bytes = n * d * bytes_per_val
combiner_reduction = no_combiner_bytes / m_agg

print(f"Total Ops/iter:      {ops_total:,.0f}")
print(f"Worker Ops/iter:     {ops_worker:,.0f}")
print(f"Compute Time/iter:   {t_comp*1000:.2f} ms")
print(f"Raw Dataset Size:    {m_data / (1024**2):.2f} MB")
print(f"Agg Bytes (W->D):    {m_agg:,} bytes ({m_agg/1024:.2f} KB)")
print(f"Bcast Bytes (D->W):  {m_bcast:,} bytes ({m_bcast/1024:.2f} KB)")
print(f"Total Comm/iter:     {m_comm:,} bytes ({m_comm/1024:.2f} KB)")
print(f"Comm / Data Ratio:   {comm_ratio_pct:.5f}%")
print(f"Comm Time/iter:      {t_comm*1000:.4f} ms")
print(f"Combiner Reduction:  {combiner_reduction:,.0f}x")
