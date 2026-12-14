#pragma once

class SymmetryConstraint {
public:
  virtual ~SymmetryConstraint() = default;

  virtual std::vector<double>
  independent_params(const gemmi::SMat33<double>& g) const = 0;

  virtual gemmi::SMat33<double>
  all_params(const std::vector<double>& p) const = 0;

  virtual std::vector<double>
  independent_gradients(
      const std::array<double,6>& all_gradients) const = 0;

  virtual size_t n_independent_params() const = 0;
};

class TriclinicConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    return {
        g.u11,
        g.u22,
        g.u33,
        g.u12,
        g.u13,
        g.u23
    };
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0], p[1], p[2],
        p[3], p[4], p[5]
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0], g[1], g[2],
        g[3], g[4], g[5]
    };
  }

  size_t n_independent_params() const override {
    return 6;
  }
};

class MonoclinicConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    return {
        g.u11,
        g.u22,
        g.u33,
        g.u13
    };
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0],
        p[1],
        p[2],
        0.0,
        p[3],
        0.0
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0],
        g[1],
        g[2],
        g[4]
    };
  }

  size_t n_independent_params() const override {
    return 4;
  }
};

class OrthorhombicConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    return {
        g.u11,
        g.u22,
        g.u33
    };
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0],
        p[1],
        p[2],
        0.0,
        0.0,
        0.0
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0],
        g[1],
        g[2]
    };
  }

  size_t n_independent_params() const override {
    return 3;
  }
};

class TetragonalConstraint : public SymmetryConstraint {
public:

    std::vector<double> independent_params(const gemmi::SMat33<double>& g) const override {
        return {0.5 * (g.u11 + g.u22), g.u33};
    } 

    gemmi::SMat33<double> all_params(const std::vector<double>& p) const override {
        assert(p.size() == 2);
        return {
            p[0], // u11
            p[0], // u22
            p[1], // u33
            0.0,  // u12
            0.0,  // u13
            0.0   // u23
        };
    }

    std::vector<double> independent_gradients(const std::array<double,6>& g) const override {
        // assuming gradients g are df/dg0, df/dg1,...etc.
        return {g[0] + g[1], g[2]};
    }

    size_t n_independent_params() const override {
        return 2;
    }
};

class HexagonalConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    double diag =
        0.5 * (g.u11 + g.u22);

    return {diag, g.u33};
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0],
        p[0],
        p[1],
        0.5 * p[0],
        0.0,
        0.0
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0] + g[1] + 0.5 * g[3],
        g[2]
    };
  }

  size_t n_independent_params() const override {
      return 2;
  }
};

class RhombohedralConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    return {
        (g.u11 + g.u22 + g.u33) / 3.0,
        (g.u12 + g.u13 + g.u23) / 3.0
    };
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0],
        p[0],
        p[0],
        p[1],
        p[1],
        p[1]
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0] + g[1] + g[2],
        g[3] + g[4] + g[5]
    };
  }

  size_t n_independent_params() const override {
    return 2;
  }
};

class CubicConstraint : public SymmetryConstraint {
public:

  std::vector<double>
  independent_params(
      const gemmi::SMat33<double>& g) const override {

    return {
        (g.u11 + g.u22 + g.u33) / 3.0
    };
  }

  gemmi::SMat33<double>
  all_params(
      const std::vector<double>& p) const override {

    return {
        p[0],
        p[0],
        p[0],
        0.0,
        0.0,
        0.0
    };
  }

  std::vector<double>
  independent_gradients(
      const std::array<double,6>& g) const override {

    return {
        g[0] + g[1] + g[2]
    };
  }

  size_t n_independent_params() const override {
    return 1;
  }
};