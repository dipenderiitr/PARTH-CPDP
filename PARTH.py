import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from ot.partial import entropic_partial_wasserstein


class PARTH:
    def __init__(
        self,
        epsilon_ot,
        alpha,
        eta_min,
        gamma=0.5,
        transported_mass=0.8,
        top_l=2,
        rho=0.1,
        delta=1e-12,
        ot_max_iter=1000,
        ot_tolerance=1e-9,
        random_state=None,
    ):
        self.epsilon_ot = epsilon_ot
        self.alpha = alpha
        self.eta_min = eta_min
        self.gamma = gamma
        self.transported_mass = transported_mass
        self.top_l = top_l
        self.rho = rho
        self.delta = delta
        self.ot_max_iter = ot_max_iter
        self.ot_tolerance = ot_tolerance
        self.random_state = random_state

    def fit_predict(self, source_features, source_labels, target_features):
        source_features = [
            np.asarray(project, dtype=float)
            for project in source_features
        ]

        source_labels = [
            np.asarray(labels).reshape(-1)
            for labels in source_labels
        ]

        target_features = np.asarray(
            target_features,
            dtype=float,
        )

        source_features, target_features = self._preprocess(
            source_features,
            target_features,
        )

        (
            source_context_nodes,
            source_context_centroids,
            source_context_projects,
            source_context_sizes,
            target_context_nodes,
            target_context_centroids,
            target_context_sizes,
        ) = self._discover_contexts(
            source_features,
            target_features,
        )

        source_mass, target_mass = self._context_masses(
            source_context_projects,
            source_context_sizes,
            target_context_sizes,
            len(source_features),
        )

        transport_plan, reciprocal_support, transport_confidence = (
            self._reciprocal_transport(
                source_context_centroids,
                target_context_centroids,
                source_mass,
                target_mass,
            )
        )

        retained_relations = self._retain_relations(
            reciprocal_support
        )

        aligned_source, context_confidence = self._align_sources(
            source_features,
            source_context_nodes,
            source_context_centroids,
            target_context_centroids,
            source_mass,
            transport_confidence,
            retained_relations,
        )

        source_matrix = np.vstack(
            aligned_source
        )

        combined_matrix = np.vstack(
            [
                source_matrix,
                target_features,
            ]
        )

        incidence_matrix, hyperedge_weights = self._build_hypergraph(
            source_context_nodes,
            target_context_nodes,
            retained_relations,
            reciprocal_support,
            source_matrix.shape[0],
            combined_matrix.shape[0],
        )

        representation = self._hypergraph_representation(
            combined_matrix,
            incidence_matrix,
            hyperedge_weights,
        )

        source_count = source_matrix.shape[0]

        source_representation = representation[:source_count]
        target_representation = representation[source_count:]

        labels = np.concatenate(
            source_labels
        )

        sample_weights = self._training_weights(
            source_labels,
            source_context_nodes,
            context_confidence,
            source_count,
        )

        classifier = GradientBoostingClassifier()

        classifier.fit(
            source_representation,
            labels,
            sample_weight=sample_weights,
        )

        probabilities = classifier.predict_proba(
            target_representation
        )[:, 1]

        return probabilities

    def _preprocess(
        self,
        source_features,
        target_features,
    ):
        feature_dimensions = {
            project.shape[1]
            for project in source_features
        }

        feature_dimensions.add(
            target_features.shape[1]
        )

        if len(feature_dimensions) != 1:
            raise ValueError(
                "All source and target projects must share the same feature space."
            )

        pooled_source = np.vstack(
            source_features
        )

        medians = np.nanmedian(
            pooled_source,
            axis=0,
        )

        medians = np.where(
            np.isnan(medians),
            0.0,
            medians,
        )

        processed_sources = []

        for project in source_features:
            project = project.copy()

            missing_rows, missing_columns = np.where(
                np.isnan(project)
            )

            project[
                missing_rows,
                missing_columns,
            ] = medians[missing_columns]

            processed_sources.append(
                project
            )

        processed_target = target_features.copy()

        missing_rows, missing_columns = np.where(
            np.isnan(processed_target)
        )

        processed_target[
            missing_rows,
            missing_columns,
        ] = medians[missing_columns]

        pooled_source = np.vstack(
            processed_sources
        )

        variance_mask = np.var(
            pooled_source,
            axis=0,
        ) > 0.0

        processed_sources = [
            project[:, variance_mask]
            for project in processed_sources
        ]

        processed_target = processed_target[
            :,
            variance_mask,
        ]

        project_means = np.vstack(
            [
                np.mean(
                    project,
                    axis=0,
                )
                for project in processed_sources
            ]
        )

        source_mean = np.mean(
            project_means,
            axis=0,
        )

        project_variances = np.vstack(
            [
                np.mean(
                    (project - source_mean) ** 2,
                    axis=0,
                )
                for project in processed_sources
            ]
        )

        source_variance = np.mean(
            project_variances,
            axis=0,
        )

        source_standard_deviation = np.sqrt(
            source_variance
        )

        processed_sources = [
            (
                project - source_mean
            )
            / (
                source_standard_deviation
                + self.delta
            )
            for project in processed_sources
        ]

        processed_target = (
            processed_target - source_mean
        ) / (
            source_standard_deviation
            + self.delta
        )

        return (
            processed_sources,
            processed_target,
        )

    def _context_count(
        self,
        instance_count,
    ):
        return min(
            instance_count,
            max(
                2,
                int(
                    np.ceil(
                        np.log2(
                            instance_count
                        )
                    )
                ),
            ),
        )

    def _seed(
        self,
        offset,
    ):
        if self.random_state is None:
            return None

        return int(
            self.random_state + offset
        )

    def _discover_contexts(
        self,
        source_features,
        target_features,
    ):
        source_context_nodes = []
        source_context_centroids = []
        source_context_projects = []
        source_context_sizes = []

        source_offset = 0

        for project_index, project in enumerate(
            source_features
        ):
            context_count = self._context_count(
                project.shape[0]
            )

            clustering = KMeans(
                n_clusters=context_count,
                random_state=self._seed(
                    project_index
                ),
            )

            context_labels = clustering.fit_predict(
                project
            )

            for context_index in range(
                context_count
            ):
                local_nodes = np.flatnonzero(
                    context_labels
                    == context_index
                )

                global_nodes = (
                    local_nodes
                    + source_offset
                )

                source_context_nodes.append(
                    global_nodes
                )

                source_context_centroids.append(
                    np.mean(
                        project[local_nodes],
                        axis=0,
                    )
                )

                source_context_projects.append(
                    project_index
                )

                source_context_sizes.append(
                    len(local_nodes)
                )

            source_offset += project.shape[0]

        target_context_count = self._context_count(
            target_features.shape[0]
        )

        target_clustering = KMeans(
            n_clusters=target_context_count,
            random_state=self._seed(
                len(source_features)
            ),
        )

        target_labels = target_clustering.fit_predict(
            target_features
        )

        target_context_nodes = []
        target_context_centroids = []
        target_context_sizes = []

        for context_index in range(
            target_context_count
        ):
            nodes = np.flatnonzero(
                target_labels
                == context_index
            )

            target_context_nodes.append(
                nodes
            )

            target_context_centroids.append(
                np.mean(
                    target_features[nodes],
                    axis=0,
                )
            )

            target_context_sizes.append(
                len(nodes)
            )

        return (
            source_context_nodes,
            np.asarray(
                source_context_centroids,
                dtype=float,
            ),
            np.asarray(
                source_context_projects,
                dtype=int,
            ),
            np.asarray(
                source_context_sizes,
                dtype=float,
            ),
            target_context_nodes,
            np.asarray(
                target_context_centroids,
                dtype=float,
            ),
            np.asarray(
                target_context_sizes,
                dtype=float,
            ),
        )

    def _context_masses(
        self,
        source_context_projects,
        source_context_sizes,
        target_context_sizes,
        source_project_count,
    ):
        source_mass = np.zeros(
            len(source_context_sizes),
            dtype=float,
        )

        for project_index in range(
            source_project_count
        ):
            indices = np.flatnonzero(
                source_context_projects
                == project_index
            )

            context_weights = (
                source_context_sizes[indices]
                ** self.gamma
            )

            context_weights = (
                context_weights
                / np.sum(
                    context_weights
                )
            )

            source_mass[indices] = (
                context_weights
                / source_project_count
            )

        target_mass = (
            target_context_sizes
            / np.sum(
                target_context_sizes
            )
        )

        return (
            source_mass,
            target_mass,
        )

    def _reciprocal_transport(
        self,
        source_centroids,
        target_centroids,
        source_mass,
        target_mass,
    ):
        difference = (
            source_centroids[:, None, :]
            - target_centroids[None, :, :]
        )

        transport_cost = np.sum(
            difference ** 2,
            axis=2,
        )

        transport_plan = entropic_partial_wasserstein(
            source_mass,
            target_mass,
            transport_cost,
            reg=self.epsilon_ot,
            m=self.transported_mass,
            numItermax=self.ot_max_iter,
            stopThr=self.ot_tolerance,
        )

        source_conditional = (
            transport_plan
            / (
                source_mass[:, None]
                + self.delta
            )
        )

        target_conditional = (
            transport_plan
            / (
                target_mass[None, :]
                + self.delta
            )
        )

        reciprocal_support = np.sqrt(
            source_conditional
            * target_conditional
        )

        reciprocal_support = np.clip(
            reciprocal_support,
            0.0,
            1.0,
        )

        transport_confidence = (
            transport_plan
            * reciprocal_support
        )

        return (
            transport_plan,
            reciprocal_support,
            transport_confidence,
        )

    def _retain_relations(
        self,
        reciprocal_support,
    ):
        source_context_count = reciprocal_support.shape[0]
        target_context_count = reciprocal_support.shape[1]

        source_top = np.zeros(
            reciprocal_support.shape,
            dtype=bool,
        )

        target_top = np.zeros(
            reciprocal_support.shape,
            dtype=bool,
        )

        source_limit = min(
            self.top_l,
            target_context_count,
        )

        target_limit = min(
            self.top_l,
            source_context_count,
        )

        for source_index in range(
            source_context_count
        ):
            selected_targets = np.argsort(
                -reciprocal_support[
                    source_index
                ],
                kind="stable",
            )[:source_limit]

            source_top[
                source_index,
                selected_targets,
            ] = True

        for target_index in range(
            target_context_count
        ):
            selected_sources = np.argsort(
                -reciprocal_support[
                    :,
                    target_index,
                ],
                kind="stable",
            )[:target_limit]

            target_top[
                selected_sources,
                target_index,
            ] = True

        retained = (
            source_top
            & target_top
            & (
                reciprocal_support
                >= self.rho
            )
        )

        return retained

    def _align_sources(
        self,
        source_features,
        source_context_nodes,
        source_centroids,
        target_centroids,
        source_mass,
        transport_confidence,
        retained_relations,
    ):
        aligned_matrix = np.vstack(
            source_features
        ).copy()

        context_confidence = np.zeros(
            len(source_context_nodes),
            dtype=float,
        )

        for source_index, nodes in enumerate(
            source_context_nodes
        ):
            target_indices = np.flatnonzero(
                retained_relations[
                    source_index
                ]
            )

            if len(target_indices) == 0:
                continue

            relation_weights = transport_confidence[
                source_index,
                target_indices,
            ]

            weight_sum = np.sum(
                relation_weights
            )

            if weight_sum <= self.delta:
                continue

            target_barycenter = np.sum(
                relation_weights[:, None]
                * target_centroids[
                    target_indices
                ],
                axis=0,
            ) / (
                weight_sum
                + self.delta
            )

            confidence = (
                weight_sum
                / (
                    source_mass[source_index]
                    + self.delta
                )
            )

            confidence = np.clip(
                confidence,
                0.0,
                1.0,
            )

            context_confidence[
                source_index
            ] = confidence

            translation = (
                self.alpha
                * confidence
                * (
                    target_barycenter
                    - source_centroids[
                        source_index
                    ]
                )
            )

            aligned_matrix[
                nodes
            ] = (
                aligned_matrix[nodes]
                + translation
            )

        aligned_sources = []

        start = 0

        for project in source_features:
            end = (
                start
                + project.shape[0]
            )

            aligned_sources.append(
                aligned_matrix[
                    start:end
                ]
            )

            start = end

        return (
            aligned_sources,
            context_confidence,
        )

    def _build_hypergraph(
        self,
        source_context_nodes,
        target_context_nodes,
        retained_relations,
        reciprocal_support,
        source_count,
        total_count,
    ):
        hyperedges = []
        hyperedge_weights = []

        for nodes in source_context_nodes:
            hyperedges.append(
                np.asarray(
                    nodes,
                    dtype=int,
                )
            )

            hyperedge_weights.append(
                1.0
            )

        for nodes in target_context_nodes:
            hyperedges.append(
                source_count
                + np.asarray(
                    nodes,
                    dtype=int,
                )
            )

            hyperedge_weights.append(
                1.0
            )

        source_indices, target_indices = np.where(
            retained_relations
        )

        for source_index, target_index in zip(
            source_indices,
            target_indices,
        ):
            source_nodes = np.asarray(
                source_context_nodes[
                    source_index
                ],
                dtype=int,
            )

            target_nodes = (
                source_count
                + np.asarray(
                    target_context_nodes[
                        target_index
                    ],
                    dtype=int,
                )
            )

            nodes = np.concatenate(
                [
                    source_nodes,
                    target_nodes,
                ]
            )

            hyperedges.append(
                nodes
            )

            hyperedge_weights.append(
                reciprocal_support[
                    source_index,
                    target_index,
                ]
            )

        row_indices = []
        column_indices = []

        for edge_index, nodes in enumerate(
            hyperedges
        ):
            row_indices.extend(
                nodes.tolist()
            )

            column_indices.extend(
                [edge_index]
                * len(nodes)
            )

        values = np.ones(
            len(row_indices),
            dtype=float,
        )

        incidence_matrix = sparse.csr_matrix(
            (
                values,
                (
                    row_indices,
                    column_indices,
                ),
            ),
            shape=(
                total_count,
                len(hyperedges),
            ),
        )

        return (
            incidence_matrix,
            np.asarray(
                hyperedge_weights,
                dtype=float,
            ),
        )

    def _propagate(
        self,
        features,
        incidence_matrix,
        hyperedge_weights,
    ):
        hyperedge_degree = np.asarray(
            incidence_matrix.sum(
                axis=0
            )
        ).reshape(-1)

        node_degree = np.asarray(
            incidence_matrix
            @ hyperedge_weights
        ).reshape(-1)

        inverse_node_degree = np.zeros_like(
            node_degree,
            dtype=float,
        )

        positive_nodes = (
            node_degree > 0
        )

        inverse_node_degree[
            positive_nodes
        ] = (
            1.0
            / np.sqrt(
                node_degree[
                    positive_nodes
                ]
            )
        )

        edge_scale = (
            hyperedge_weights
            / (
                hyperedge_degree
                + self.delta
            )
        )

        normalized_features = (
            inverse_node_degree[:, None]
            * features
        )

        edge_features = (
            incidence_matrix.T
            @ normalized_features
        )

        edge_features = (
            edge_scale[:, None]
            * edge_features
        )

        propagated_features = (
            incidence_matrix
            @ edge_features
        )

        propagated_features = (
            inverse_node_degree[:, None]
            * propagated_features
        )

        return np.asarray(
            propagated_features
        )

    def _hypergraph_representation(
        self,
        features,
        incidence_matrix,
        hyperedge_weights,
    ):
        first_order = self._propagate(
            features,
            incidence_matrix,
            hyperedge_weights,
        )

        second_order = self._propagate(
            first_order,
            incidence_matrix,
            hyperedge_weights,
        )

        return np.concatenate(
            [
                features,
                first_order,
                second_order,
            ],
            axis=1,
        )

    def _training_weights(
        self,
        source_labels,
        source_context_nodes,
        context_confidence,
        total_source_count,
    ):
        source_project_count = len(
            source_labels
        )

        instance_confidence = np.zeros(
            total_source_count,
            dtype=float,
        )

        for context_index, nodes in enumerate(
            source_context_nodes
        ):
            instance_confidence[
                nodes
            ] = context_confidence[
                context_index
            ]

        confidence_factor = (
            self.eta_min
            + (
                1.0
                - self.eta_min
            )
            * instance_confidence
        )

        sample_weights = np.zeros(
            total_source_count,
            dtype=float,
        )

        source_offset = 0

        for labels in source_labels:
            project_size = len(
                labels
            )

            project_indices = np.arange(
                source_offset,
                source_offset
                + project_size,
            )

            observed_classes = np.unique(
                labels
            )

            class_count = len(
                observed_classes
            )

            project_class_mass = (
                total_source_count
                / (
                    source_project_count
                    * class_count
                )
            )

            for class_label in observed_classes:
                local_class_indices = np.flatnonzero(
                    labels
                    == class_label
                )

                global_class_indices = project_indices[
                    local_class_indices
                ]

                group_confidence = confidence_factor[
                    global_class_indices
                ]

                group_total = np.sum(
                    group_confidence
                )

                sample_weights[
                    global_class_indices
                ] = (
                    project_class_mass
                    * group_confidence
                    / (
                        group_total
                        + self.delta
                    )
                )

            source_offset += project_size

        return sample_weights
