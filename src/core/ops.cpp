// Host forms of the operations a backend may leave to the base class (see core/ops.h).
#include "core/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/assignment.h"

namespace jmt {
namespace {

std::vector<float> read(const TensorPtr& t) {
  std::vector<float> v(t->size());
  if (!v.empty()) t->read(v.data());
  return v;
}

}  // namespace

TensorPtr Ops::rotary_keypoints(const TensorPtr& x, const TensorPtr& cos, const TensorPtr& sin, int heads) {
  const int pairs = x->c / heads / 2;
  if (cos->n() != x->n() || cos->c != pairs || sin->n() != x->n() || sin->c != pairs)
    throw std::runtime_error("rotary: shape mismatch");
  std::vector<float> v = read(x);
  rotary_rows(v.data(), read(cos).data(), read(sin).data(), x->n(), heads, pairs);
  return upload(v.data(), x->h, x->w, x->c);
}

TensorPtr Ops::gather_rows(const TensorPtr& x, const std::vector<int>& rows) {
  const std::vector<float> v = read(x);
  std::vector<float> out(rows.size() * static_cast<size_t>(x->c));
  for (size_t r = 0; r < rows.size(); ++r) {
    if (rows[r] < 0 || rows[r] >= x->n()) throw std::runtime_error("gather_rows: index out of range");
    std::copy_n(v.data() + static_cast<size_t>(rows[r]) * x->c, x->c, out.data() + r * x->c);
  }
  return upload(out.data(), 1, static_cast<int>(rows.size()), x->c);
}

void Ops::assignment(const TensorPtr& a, const TensorPtr& b, const TensorPtr& za, const TensorPtr& zb,
                     std::vector<int>* best0, std::vector<float>* max0, std::vector<int>* best1,
                     std::vector<float>* max1) {
  if (a->c != b->c || za->n() != a->n() || zb->n() != b->n() || za->c != 1 || zb->c != 1)
    throw std::runtime_error("assignment: shape mismatch");
  assignment_host(read(a).data(), a->n(), read(b).data(), b->n(), a->c, read(za).data(), read(zb).data(),
                  [](int n, const std::function<void(int, int)>& fn) { if (n > 0) fn(0, n); }, best0, max0, best1, max1);
}

void Ops::sparse_nearest(const std::vector<PointPair>& a, const std::vector<PointPair>& b,
                         std::vector<int>& best0, std::vector<int>& best1) {
  best0.assign(a.size(), -1);
  best1.assign(b.size(), -1);
  // Contiguous coordinates let the compiler vectorize the distance loop over b.
  std::vector<float> bx(b.size()), by(b.size()), bu(b.size()), bv(b.size());
  for (size_t j = 0; j < b.size(); ++j) {
    bx[j] = b[j][0], by[j] = b[j][1], bu[j] = b[j][2], bv[j] = b[j][3];
  }
  std::vector<float> row(b.size()), col_min(b.size(), INFINITY);
  for (size_t i = 0; i < a.size(); ++i) {
    const auto [x, y, u, v] = a[i];
    for (size_t j = 0; j < b.size(); ++j) {
      const float dx = x - bx[j], dy = y - by[j], du = u - bu[j], dv = v - bv[j];
      row[j] = dx * dx + dy * dy + du * du + dv * dv;
    }
    float row_min = INFINITY;
    for (size_t j = 0; j < b.size(); ++j) {
      const float d = row[j];
      if (d < row_min) row_min = d, best0[i] = static_cast<int>(j);
      if (d < col_min[j]) col_min[j] = d, best1[j] = static_cast<int>(i);
    }
  }
}

}  // namespace jmt
