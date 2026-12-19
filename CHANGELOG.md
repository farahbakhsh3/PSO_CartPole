# Changelog

## [Unreleased]

### Fixed
- Give each PSO particle its own state and copy personal/global best positions to prevent swarm members from aliasing the same mutable arrays.

### Documentation
- Documented the PSO controller, fitness calculation, parameters, dependencies, execution, legacy Gym API expectations, and known limitations.
