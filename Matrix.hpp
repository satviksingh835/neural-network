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
	std::vector<std::vector<double>> data;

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
		for (double& x : data[row]) {
			x /= scalar;
		}
	}

	void row_operation(double scalar, unsigned int subRow, unsigned int targetRow) {
		for (unsigned int j = 0; j < get_cols(); j++) {
			data[targetRow][j] -= scalar * data[subRow][j];
		}
	}

	double zero_tolerance() const {
		double largest = 0.0;
		for (const auto& row : data) {
			for (double x : row) largest = std::max(largest, std::abs(x));
		}
		return REL_EPS * largest;
	}

	// Row (at or below startRow) with the largest |entry| in col, or -1 if
	// that entry is effectively zero (below tol).
	static int find_pivot(const Matrix& m, unsigned int col, unsigned int startRow, double tol) {
		unsigned int best = startRow;
		for (unsigned int r = startRow + 1; r < m.get_rows(); r++) {
			if (std::abs(m.data[r][col]) > std::abs(m.data[best][col])) best = r;
		}
		return std::abs(m.data[best][col]) <= tol ? -1 : static_cast<int>(best);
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
			std::swap(lu[pivotRow], lu[best]);
			std::swap(perm[pivotRow], perm[best]);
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
	Matrix(unsigned int rows, unsigned int cols)
		: rows(rows), cols(cols), data(rows, std::vector<double>(cols, 0.0)) {}

	Matrix() : Matrix(0, 0) {}
	
	unsigned int get_rows() const { return rows; }
	unsigned int get_cols() const { return cols; }

	std::vector<double> get_col(unsigned int col) const {
		if (col >= cols) {
			throw std::out_of_range("Column index is out of bounds");
		}
		std::vector<double> column;
		for (unsigned int i = 0; i < get_rows(); i++) {
			column.push_back(data[i][col]);
		}
		return column;
	}

	friend std::ostream& operator<<(std::ostream& out, const Matrix& matrix) {
		out << std::fixed;
		for (const auto& row : matrix.data) {
			for (double x : row) {
				out << x << " ";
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
		data[row] = newRow;
	}

	std::vector<double>& operator[](unsigned int row) {
		check_row(row);
		return data[row];
	}

	const std::vector<double>& operator[](unsigned int row) const {
		check_row(row);
		return data[row];
	}

	Matrix operator+(const Matrix& other) const {
		if (rows != other.rows || cols != other.cols) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		Matrix sum(rows, cols);
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int j = 0; j < get_cols(); j++) {
				sum[i][j] = data[i][j] + other[i][j];
			}
		}
		return sum;
	}

	Matrix operator-(const Matrix& other) const{
		if (rows != other.rows || cols != other.cols) {
			throw std::invalid_argument("dimensionality mismatch");
		}
		Matrix diff(rows, cols);
		for (unsigned int i = 0; i < rows; i++){
			for (unsigned int j = 0; j < cols; j++){
				diff[i][j] = data[i][j] - other[i][j];
			}
		}
		return diff;
	}

	Matrix operator*(const Matrix& other) const {
		if (cols != other.rows) {
			throw std::invalid_argument("columns of " + std::to_string(cols) +
										" is not the same as " + std::to_string(other.rows));
		}
		Matrix product(rows, other.cols);
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int j = 0; j < other.get_cols(); j++) {
				for (unsigned int k = 0; k < get_cols(); k++) {
					product[i][j] += data[i][k] * other[k][j];
				}
			}
		}
		return product;
	}

	Matrix operator*(double scalar) const {
		Matrix product(rows, cols);
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int j = 0; j < get_cols(); j++) {
				product[i][j] = scalar * data[i][j];
			}
		}
		return product;
	}

	friend Matrix operator*(double scalar, const Matrix& matrix) { return matrix * scalar; }

	void rref() {
		const double tol = zero_tolerance();
		unsigned int pivotRow = 0;
		for (unsigned int col = 0; col < get_cols() && pivotRow < get_rows(); col++) {
			int best = find_pivot(*this, col, pivotRow, tol);
			if (best < 0) continue;
			std::swap(data[pivotRow], data[best]);
			scale_row(data[pivotRow][col], pivotRow);
			for (unsigned int r = 0; r < get_rows(); r++) {
				if (r == pivotRow) continue;
				row_operation(data[r][col], pivotRow, r);
				data[r][col] = 0;
			}
			pivotRow++;
		}
	}

	Matrix T() const {
		Matrix transpose(cols, rows);
		for (unsigned int i = 0; i < get_rows(); i++) {
			for (unsigned int j = 0; j < get_cols(); j++) {
				transpose[j][i] = data[i][j];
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
