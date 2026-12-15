#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

class Matrix {
    private:
	// Pivots smaller than REL_EPS * (largest |entry|) count as zero.
	static constexpr double REL_EPS = 1e-12;

	unsigned int rows = 0;
	unsigned int cols = 0;
	// Row-major, contiguous, and owned outright. A vector of row vectors
	// spreads a matrix over as many allocations as it has rows, which costs a
	// pointer chase per row and defeats the cache in the multiply; training
	// does that millions of times.
	//
	// The buffer is held as a bare pointer rather than a vector so the class
	// states its own ownership: it allocates in its constructors, releases in
	// its destructor, and hands the buffer over rather than copying it when a
	// matrix is moved.
	// count is declared before data because members are initialised in the
	// order they are declared here, not in the order the constructor lists
	// them, and data's size comes from count.
	size_t count = 0;
	double* data = nullptr;

	double& at(unsigned int row, unsigned int col) { return data[row * cols + col]; }
	double at(unsigned int row, unsigned int col) const { return data[row * cols + col]; }

	void check_row(unsigned int row) const {
		if (row >= get_rows()) {
			throw std::out_of_range("row index is out of bounds");
		}
	}

	void scale_row(double scalar, unsigned int row) {
		check_row(row);
		if (scalar == 0.0) {
			throw std::invalid_argument("scalar is 0");
		}
		for (unsigned int j = 0; j < cols; j++) {
			at(row, j) /= scalar;
		}
	}

	void row_operation(double scalar, unsigned int subRow, unsigned int targetRow) {
		for (unsigned int j = 0; j < get_cols(); j++) {
			at(targetRow, j) -= scalar * at(subRow, j);
		}
	}

	double zero_tolerance() const {
		double largest = 0.0;
		for (size_t i = 0; i < count; i++) largest = std::max(largest, std::abs(data[i]));
		return REL_EPS * largest;
	}

	// Row (at or below startRow) with the largest |entry| in col, or -1 if
	// that entry is effectively zero (below tol).
	static int find_pivot(const Matrix& m, unsigned int col, unsigned int startRow, double tol) {
		unsigned int best = startRow;
		for (unsigned int r = startRow + 1; r < m.get_rows(); r++) {
			if (std::abs(m.at(r, col)) > std::abs(m.at(best, col))) best = r;
		}
		return std::abs(m.at(best, col)) <= tol ? -1 : static_cast<int>(best);
	}

	// Gaussian elimination with partial pivoting. `lu` ends up with U on and
	// above the diagonal and the multipliers of L below it; `perm` is P.
	// Returns the rank, i.e. the number of pivots found.
	unsigned int lu_decompose(Matrix& lu, Matrix& perm) const {
		lu = *this;
		const double tol = zero_tolerance();
		perm = Matrix(rows, rows);
		for (unsigned int i = 0; i < get_rows(); i++) {
			perm[i][i] = 1;
		}
		unsigned int pivotRow = 0;
		for (unsigned int col = 0; col < get_cols() && pivotRow < get_rows(); col++) {
			int best = find_pivot(lu, col, pivotRow, tol);
			if (best < 0) continue;
			lu.swap_rows(pivotRow, static_cast<unsigned int>(best));
			perm.swap_rows(pivotRow, static_cast<unsigned int>(best));
			for (unsigned int row = pivotRow + 1; row < get_rows(); row++) {
				double factor = lu[row][col] / lu[pivotRow][col];
				lu[row][col] = factor;
				for (unsigned int j = col + 1; j < get_cols(); j++) {
					lu[row][j] -= factor * lu[pivotRow][j];
				}
			}
			pivotRow++;
		}
		return pivotRow;
	}

    public:
	// A view onto one row of the flat buffer, so m[i][j] keeps working now
	// that there is no row vector to hand back.
	class RowView {
		double* entries;

	    public:
		RowView(double* entries) : entries(entries) {}
		double& operator[](unsigned int col) { return entries[col]; }
		double operator[](unsigned int col) const { return entries[col]; }
	};

	class ConstRowView {
		const double* entries;

	    public:
		ConstRowView(const double* entries) : entries(entries) {}
		double operator[](unsigned int col) const { return entries[col]; }
	};

	Matrix(unsigned int rows, unsigned int cols)
		: rows(rows), cols(cols),
		  count(static_cast<size_t>(rows) * cols),
		  data(count > 0 ? new double[count]() : nullptr) {}


	Matrix() : Matrix(0, 0) {}

	// Owning a buffer by hand means saying what happens in all five cases, not
	// only the one that allocates.

	~Matrix() { delete[] data; }

	Matrix(const Matrix& other)
		: rows(other.rows), cols(other.cols), count(other.count),
		  data(other.count > 0 ? new double[other.count] : nullptr) {
		std::copy(other.data, other.data + other.count, data);
	}

	// Moving hands the buffer over instead of copying it. This is not a nicety:
	// every operator here returns a Matrix by value, and the weight matrix of
	// the first layer is 128 by 784, so copying one on every return would mean
	// copying eight hundred kilobytes millions of times over a training run.
	Matrix(Matrix&& other) noexcept
		: rows(other.rows), cols(other.cols), count(other.count), data(other.data) {
		other.data = nullptr;
		other.count = 0;
		other.rows = other.cols = 0;
	}

	Matrix& operator=(const Matrix& other) {
		if (this == &other) return *this;
		double* fresh = other.count > 0 ? new double[other.count] : nullptr;
		std::copy(other.data, other.data + other.count, fresh);
		delete[] data;
		data = fresh;
		rows = other.rows;
		cols = other.cols;
		count = other.count;
		return *this;
	}

	Matrix& operator=(Matrix&& other) noexcept {
		if (this == &other) return *this;
		delete[] data;
		data = other.data;
		rows = other.rows;
		cols = other.cols;
		count = other.count;
		other.data = nullptr;
		other.count = 0;
		other.rows = other.cols = 0;
		return *this;
	}

	unsigned int get_rows() const { return rows; }
	unsigned int get_cols() const { return cols; }

	std::vector<double> get_col(unsigned int col) const {
		if (col >= cols) {
			throw std::out_of_range("Column index is out of bounds");
		}
		std::vector<double> column;
		for (unsigned int i = 0; i < get_rows(); i++) {
			column.push_back(at(i, col));
		}
		return column;
	}

	friend std::ostream& operator<<(std::ostream& out, const Matrix& matrix) {
		out << std::fixed;
		for (unsigned int i = 0; i < matrix.get_rows(); i++) {
			for (unsigned int j = 0; j < matrix.get_cols(); j++) {
				out << matrix.at(i, j) << " ";
			}
			out << '\n';
		}
		return out;
	}

	void modify_row(unsigned int row, const std::vector<double>& newRow) {
		check_row(row);
		if (newRow.size() != static_cast<size_t>(cols)) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		std::copy(newRow.begin(), newRow.end(), data + static_cast<size_t>(row) * cols);
	}

	void swap_rows(unsigned int a, unsigned int b) {
		check_row(a);
		check_row(b);
		if (a == b) return;
		for (unsigned int j = 0; j < cols; j++) {
			std::swap(at(a, j), at(b, j));
		}
	}

	// Sets every entry back to zero without giving up the allocation, so a
	// gradient accumulator can be reused across epochs.
	void fill_zero() { std::fill(data, data + count, 0.0); }

	RowView operator[](unsigned int row) {
		check_row(row);
		return RowView(data + static_cast<size_t>(row) * cols);
	}

	ConstRowView operator[](unsigned int row) const {
		check_row(row);
		return ConstRowView(data + static_cast<size_t>(row) * cols);
	}

	Matrix operator+(const Matrix& other) const {
		Matrix sum = *this;
		sum += other;
		return sum;
	}

	Matrix operator-(const Matrix& other) const {
		Matrix diff = *this;
		diff -= other;
		return diff;
	}

	// In-place forms, so accumulating a sum over a dataset does not allocate a
	// fresh matrix per example.
	Matrix& operator+=(const Matrix& other) {
		if (rows != other.rows || cols != other.cols) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		for (size_t i = 0; i < count; i++) {
			data[i] += other.data[i];
		}
		return *this;
	}

	Matrix& operator-=(const Matrix& other) {
		if (rows != other.rows || cols != other.cols) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		for (size_t i = 0; i < count; i++) {
			data[i] -= other.data[i];
		}
		return *this;
	}

	Matrix& operator*=(double scalar) {
		for (size_t i = 0; i < count; i++) data[i] *= scalar;
		return *this;
	}

	Matrix operator*(const Matrix& other) const {
		if (cols != other.rows) {
			throw std::invalid_argument("columns of " + std::to_string(cols) +
										" is not the same as " + std::to_string(other.rows));
		}
		Matrix product(rows, other.cols);
		// i-k-j order so the inner loop walks both `other` and `product` along
		// their rows, which is the contiguous direction.
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int k = 0; k < get_cols(); k++) {
				const double scalar = at(i, k);
				if (scalar == 0.0) continue;
				for (unsigned int j = 0; j < other.get_cols(); j++) {
					product.at(i, j) += scalar * other.at(k, j);
				}
			}
		}
		return product;
	}

	Matrix operator*(double scalar) const {
		Matrix product = *this;
		product *= scalar;
		return product;
	}

	friend Matrix operator*(double scalar, const Matrix& matrix) { return matrix * scalar; }

	// thisT * other, without building the transpose first. The backward pass
	// wants Wt * delta once per layer per example, and materialising Wt copies
	// the whole weight matrix every time.
	Matrix transpose_times(const Matrix& other) const {
		if (rows != other.rows) {
			throw std::invalid_argument("rows of " + std::to_string(rows) +
										" is not the same as " + std::to_string(other.rows));
		}
		Matrix product(cols, other.cols);
		for (unsigned int k = 0; k < rows; k++) {
			for (unsigned int i = 0; i < cols; i++) {
				const double scalar = at(k, i);
				if (scalar == 0.0) continue;
				for (unsigned int j = 0; j < other.get_cols(); j++) {
					product.at(i, j) += scalar * other.at(k, j);
				}
			}
		}
		return product;
	}

	// Adds column * rowVectorT to this matrix. That outer product is the weight
	// gradient, and it is the largest matrix in the backward pass, so it is
	// accumulated in place rather than built and then added.
	void add_outer_product(const Matrix& column, const Matrix& rowVector) {
		if (column.get_cols() != 1 || rowVector.get_cols() != 1) {
			throw std::invalid_argument("outer product needs two column vectors");
		}
		if (column.get_rows() != rows || rowVector.get_rows() != cols) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		for (unsigned int i = 0; i < rows; i++) {
			const double scalar = column.at(i, 0);
			if (scalar == 0.0) continue;
			for (unsigned int j = 0; j < cols; j++) {
				at(i, j) += scalar * rowVector.at(j, 0);
			}
		}
	}

	void rref() {
		const double tol = zero_tolerance();
		unsigned int pivotRow = 0;
		for (unsigned int col = 0; col < get_cols() && pivotRow < get_rows(); col++) {
			int best = find_pivot(*this, col, pivotRow, tol);
			if (best < 0) continue;
			swap_rows(pivotRow, static_cast<unsigned int>(best));
			scale_row(at(pivotRow, col), pivotRow);
			for (unsigned int r = 0; r < get_rows(); r++) {
				if (r == pivotRow) continue;
				row_operation(at(r, col), pivotRow, r);
				at(r, col) = 0;
			}
			pivotRow++;
		}
	}

	Matrix T() const {
		Matrix transpose(cols, rows);
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int j = 0; j < get_cols(); j++) {
				transpose.at(j, i) = at(i, j);
			}
		}
		return transpose;
	}

	Matrix LU() const {
		Matrix lu(0, 0), perm(0, 0);
		lu_decompose(lu, perm);
		return lu;
	}

	Matrix upper_right() const {
		Matrix upperRight = LU();
		for (unsigned int row = 0; row < get_rows(); row++) {
			for (unsigned int col = 0; col < row && col < get_cols(); col++) {
				upperRight[row][col] = 0;
			}
		}
		return upperRight;
	}

	Matrix lower_left() const {
		Matrix lu = LU();
		Matrix lowerLeft(rows, rows);
		unsigned int diagonal = std::min(rows, cols);
		for (unsigned int row = 0; row < get_rows(); row++) {
			for (unsigned int col = 0; col < row && col < get_cols(); col++) {
				lowerLeft[row][col] = lu[row][col];
			}
			if (row < diagonal) {
				lowerLeft[row][row] = 1;
			}
		}
		return lowerLeft;
	}

	Matrix permutation() const {
		Matrix lu(0, 0), perm(0, 0);
		lu_decompose(lu, perm);
		return perm;
	}

	Matrix inverse() const {
		if (rows != cols) {
			throw std::invalid_argument("only square matrices have an inverse");
		}
		Matrix lu(0, 0), perm(0, 0);
		if (lu_decompose(lu, perm) < get_rows()) {
			throw std::invalid_argument("singular matrix has no inverse");
		}
		Matrix result(rows, cols);
		for (unsigned int col = 0; col < get_cols(); col++) {
			std::vector<double> y(rows, 0.0);
			std::vector<double> x(rows, 0.0);
			// Forward substitution: L y = P e_col
			for (unsigned int row = 0; row < get_rows(); row++) {
				double value = perm[row][col];
				for (unsigned int j = 0; j < row; j++) {
					value -= lu[row][j] * y[j];
				}
				y[row] = value;
			}
			// Back substitution: U x = y
			for (unsigned int row = rows; row-- > 0;) {
				double value = y[row];
				for (unsigned int j = row + 1; j < get_cols(); j++) {
					value -= lu[row][j] * x[j];
				}
				x[row] = value / lu[row][row];
			}
			for (unsigned int row = 0; row < get_rows(); row++) {
				result[row][col] = x[row];
			}
		}
		return result;
	}
};
