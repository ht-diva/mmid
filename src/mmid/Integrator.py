import os
import warnings
import pandas as pd
from mofapy2.run.entry_point import entry_point
import mofax as mfx
from mvlearn.decomposition import AJIVE

from .utils import *


### Integration object
class Integrator:
    def __init__(self, mod_dict, seed, out_path, dpi):
        print('\n\n\n---------- INTEGRATION')
        self.seed = seed
        self.out_path = out_path
        self.dpi = dpi

        self.mod_dict_df = {}  # dictionary of modalities to integrate (to be populated)
        self.mod_dict_n_factors = {}  # dictionary of number of factors for the modalities to integrate (to be populated)
        self.mod_dict_type = {}  # dictionary of modalities' types (to be populated)
        for mod_key, mod_obj in mod_dict.items():  # iterate over passed modalities
            n_factors = mod_obj.get_n_factors()  # number of factors for the current modality
            if n_factors > 0:  # the modality should be integrated
                # Include df in the dictionary of modalities to integrate and store number of factors and type
                self.mod_dict_df[mod_key] = mod_obj.get_df().copy()[mod_obj.get_cov()]  # restrict to the chosen set of covariates
                self.mod_dict_n_factors[mod_key] = n_factors
                self.mod_dict_type[mod_key] = mod_obj.get_type()
        self.n_modalities = len(self.mod_dict_df)  # number of modalities to integrate


    # This function integrates the desired modalities
    def fit_transform(self):
        pass




# Multi-Omics Factor Analysis (MOFA)
class Mofa(Integrator):
    def __init__(self, mod_dict, seed, out_path, dpi, data_df, dropR2, dropR2_posteriori):
        super().__init__(mod_dict, seed, out_path, dpi)
        self.out_path = os.path.join(self.out_path, "MOFA")
        self.dropR2 = dropR2
        self.dropR2_posteriori = dropR2_posteriori
        self.data_df = data_df
        if self.dropR2 > 0:  # number of MOFA factors based on explained R2
            self.n_factors = 10 if self.dropR2_posteriori else sum(len(x.columns) for x in self.mod_dict_df.values())  # arbitrary (high) initial value for MOFA factors, which will be determined by the explained R2
        else:  # number of MOFA factors selected a-priori
            self.n_factors = sum(self.mod_dict_n_factors.values())  # the number of MOFA factors is the sum of n_factors over all the modalities to integrate
        if self.n_modalities < 2:  # less than two modalities to integrate: MOFA not possible (raise exception)
            raise Exception("Invalid number of data modalities to integrate: MOFA can only run with at least two modalities.")

        # MOFA data structures
        self.full_idx = get_union_index(df_iterable=self.mod_dict_df.values())  # full set of indices (union)
        for mod_key, mod_df in self.mod_dict_df.items():  # iterate over the data to integrate, modality by modality
            mod_df, _ = std_scale(df=mod_df.copy())  # scale prior to MOFA as a best practice
            if self.data_df:  # dataframe format
                self.mod_dict_df[mod_key] = self.get_structure_df(df=mod_df, view=mod_key)  # convert dataset to MOFA data structure
            else:  # matrix format
                self.mod_dict_df[mod_key] = self.get_structure_matrix(df=mod_df)
        
        # MOFA unified data structure for training
        self.df = pd.concat([x for x in self.mod_dict_df.values()], ignore_index=True) if self.data_df else [[x] for x in self.mod_dict_df.values()]


    # This function converts a given dataframe (df) into its corresponding MOFA data structure (dataframe format), named after view
    def get_structure_df(self, df, view):
        df_ = df.copy()
        df_['sample'] = df_.index
        df_['sample'] = df_['sample'].astype(str)
        df_ = df_.melt(id_vars=['sample'], var_name='feature')
        df_['group'] = '-'
        #df_['view'] = '-' + view
        df_['view'] = view
        return df_
    

    # This function converts a given dataframe (df) into its corresponding MOFA data structure (matrix format); full_idx is the full set of sample indices to integrate
    def get_structure_matrix(self, df):
        return pd.concat([df, pd.DataFrame(data=None, index=list(self.full_idx.difference(set(df.index))), columns=df.columns)]).sort_index()
    

    # This function fits MOFA and saves the model to self.out_path
    def fit(self):
        ent = entry_point()  # initialize the entry point for MOFA

        # Load data to MOFA object
        if self.data_df:  # dataframe format
            ent.set_data_df(self.df)
        else:  # matrix format
            ent.set_data_matrix(self.df, 
                                views_names=list(self.mod_dict_df.keys()), 
                                groups_names=['-'], 
                                samples_names=[self.df[0][0].index.astype(str)], 
                                features_names=[x[0].columns for x in self.df])

        # Model hyperparameters
        likelihoods = {}  # likelihoods based on modalities' types
        for mod_key, mod_type in self.mod_dict_type.items():
            likelihoods[mod_key] = "gaussian" if mod_type=="continuous" else ("bernoulli" if mod_type=="binary" else ("poisson" if mod_type=="count" else "unknown"))
            if mod_type != "continuous":
                raise Exception("MOFA does not currently support non-continuous datasets")
        ent.set_model_options(factors=self.n_factors, spikeslab_weights=True, ard_weights=True)#, likelihoods=likelihoods)

        # Training options
        ent.set_train_options(convergence_mode="fast", dropR2=(-1.0 if self.dropR2_posteriori else self.dropR2), gpu_mode=False, seed=self.seed)

        # Train MOFA
        ent.build()
        ent.run()

        # Save the output
        outfile = os.path.join(self.out_path, "mofaModel.hdf5")
        ent.save(outfile=outfile)

        print("MOFA trained successfully. Output model saved to:", outfile)
        return outfile


    # This function applies MOFA and returns the integrated dataset
    def fit_transform(self):
        in_path = self.fit()  # train MOFA and get path for the saved model
        m = mfx.mofa_model(in_path)  # load model
        df_ = m.get_factors(df=True)  # integrated dataset (n_samples x n_factors)
        df_.index = df_.index.astype('int64')
        factors_keep = list(df_.columns)
        if self.dropR2_posteriori:  # dropping here factors explaining R2<self.dropR2 in each of the modalities
            r2 = m.get_r2()  # matrix of explained variance
            factors_keep = list(dict.fromkeys(r2[r2['R2'] >= self.dropR2 * 100]['Factor'].to_list()))  # list of factors with R2>=self.dropR2 in at least one modality
            df_ = df_[factors_keep]
        self.save_interpretation(model=m, factors=factors_keep)  # save MOFA interpretation based on model weights
        print('Factors matrix (integrated dataset) shape', df_.shape, '(n_samples x n_factors)')
        m.close()  # close model
        return df_
    

    # This function saves some intepretations of the fitted MOFA model, based on its weights
    def save_interpretation(self, model, factors):
        df_ = model.get_weights(df=True)[factors]

        # Heatmap original features - MOFA factors
        fig, ax = plt.subplots(figsize=(10,15))
        sns.heatmap(df_, center=0., cmap='vlag', ax=ax, xticklabels=True, yticklabels=True)
        plt.title('MOFA weights - Heatmap')
        plt.savefig(os.path.join(self.out_path, 'heatmap.png'), dpi=self.dpi, bbox_inches='tight')
        plt.close()

        # Contribution of modalities to MOFA factors
        mfx.plot_r2(model, cmap='Blues', factors=factors).savefig(os.path.join(self.out_path, 'mod_contrib.png'), 
                                                                  dpi=self.dpi, bbox_inches='tight')
        plt.close()

        # Variance explained by MOFA factors
        print('\n')
        r2_mat = model.get_r2(factors=factors)  # matrix of explained variance
        r2 = r2_mat['R2'].sum()
        print(f'Total R2 explained by MOFA: {r2}%')
        print('\n')
        print('Variance explained by every view:')
        print(model.calculate_variance_explained(factors=factors))
        print('\n')
        print('Variance explained by every view (details):')
        print(r2_mat)

        print('\n')
        print('Weights matrix shape', df_.shape, '(n_features x n_factors)')




# Angle-based Joint and Individual Variation Explained (AJIVE)
class Ajive(Integrator):
    def __init__(self, mod_dict, seed, out_path, dpi, n_elbows):
        super().__init__(mod_dict, seed, out_path, dpi)
        print('--- AJIVE')
        self.out_path = os.path.join(self.out_path, "AJIVE")
        os.makedirs(self.out_path, exist_ok=True)
        self.n_elbows = n_elbows
        if self.n_modalities < 2:  # less than two modalities to integrate: AJIVE not possible (raise exception)
            raise Exception("Invalid number of data modalities to integrate: AJIVE can only run with at least two modalities.")

        # AJIVE data structure
        first_done = False  # iteration marker
        self.df = None  # input data structure (to be populated)
        for mod_df in self.mod_dict_df.values():  # iterate over the data to integrate, modality by modality
            if first_done:
                self.df = self.df.join(mod_df, how="inner")  # joining modalities to integrate, as AJIVE works only on joint data (same samples in all modalities)
            else:
                self.df = mod_df.copy()
                first_done = True  # update iteration marker
        self.index = self.df.index  # index of subjects for AJIVE
        for mod_key, mod_df in self.mod_dict_df.items():
            self.mod_dict_df[mod_key] = self.df[mod_df.columns]  # restricting data to only the subjects having all the modalities
            self.mod_dict_df[mod_key], _ = std_scale(df=self.mod_dict_df[mod_key].copy())  # scale prior to AJIVE as a best practice
            if self.mod_dict_type[mod_key] != "continuous":
                warnings.warn("Applying AJIVE to non-continuous dataset.")
                print("Applying AJIVE to non-continuous dataset.")
        
        # AJIVE unified data structure for training
        self.df = [x for x in self.mod_dict_df.values()]


    # This function applies AJIVE and returns the integrated dataset
    def fit_transform(self):
        ajive = AJIVE(init_signal_ranks=(list(self.mod_dict_n_factors.values()) if self.n_elbows<=0 else None), n_elbows=self.n_elbows, verbose=True, random_state=self.seed)

        # Fit AJIVE
        self.joint_mats = ajive.fit_transform(self.df)  # joint matrices
        self.individual_mats = ajive.individual_mats_  # individual matrices
        df_inv = ajive.inverse_transform(self.joint_mats)
        self.residual_mats = [orig - j_t for orig, j_t in zip(self.df, df_inv)]  # residual matrices

        print("Joint rank:", ajive.joint_rank_)
        print("Individual ranks:", ajive.individual_ranks_, "(for", list(self.mod_dict_df.keys()), "respectively)")

        # Returning the low-dimensional integrated matrix (joining joint and individual scores)
        df_ = pd.DataFrame(data=ajive.joint_scores_, index=self.index, columns=["Joint" + str(i+1) for i in range(ajive.joint_rank_)])
        j = 0  # counter initialization
        for mod_key in self.mod_dict_df.keys():  # joining individual scores
            ind_ajive = pd.DataFrame(data=ajive.individual_scores_[j], index=self.df[j].index, columns=[mod_key + "_Individual" + str(i+1) for i in range(ajive.individual_ranks_[j])])
            df_ = df_.join(ind_ajive, how="inner")
            j = j+1  # counter update
        self.save_interpretation(joint_scores=ajive.joint_scores_, individual_weights=ajive.individual_loadings_)  # save AJIVE interpretation
        print('Factors matrix (integrated dataset) shape', df_.shape, '(n_samples x n_factors)')
        df_.to_csv(os.path.join(self.out_path, "integrated_df.csv"))  # save the output
        return df_
    

    # This function saves some intepretations of the fitted AJIVE model, based on its weights
    def save_interpretation(self, joint_scores, individual_weights):
        print('\n')
        print("Variance explained for every modality:", self.explained_variance_ratio())
        self.plot_explained_variance(var_explained=self.explained_variance_ratio())
        self.plot_blocks()

        # Heatmap original features - AJIVE factors
        i = 0  # counter initialization
        for mod_key in self.mod_dict_df.keys():
            # Calculate joint weights
            joint_weights = (joint_scores.T @ self.joint_mats[i]).T
            joint_weights = joint_weights / np.linalg.norm(joint_weights, axis=0, keepdims=True)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(40,15))
            # Joint weights
            df_ = pd.DataFrame(data=joint_weights, index=self.df[i].columns, columns=("Joint" + str(j+1) for j in range(joint_weights.shape[1])))
            sns.heatmap(df_, center=0., cmap='vlag', ax=ax1, xticklabels=True, yticklabels=True)
            ax1.set_title('AJIVE ' + mod_key + ' joint weights - Heatmap')
            print(mod_key, 'joint weights matrix shape', df_.shape, '(n_features x n_factors)')

            # Individual weights
            df_ = pd.DataFrame(data=individual_weights[i], index=self.df[i].columns, columns=("Individual" + str(j+1) for j in range(individual_weights[i].shape[1])))
            #fig, ax = plt.subplots(figsize=(10,15))
            sns.heatmap(df_, center=0., cmap='vlag', ax=ax2, xticklabels=True, yticklabels=True)
            ax2.set_title('AJIVE ' + mod_key + ' individual weights - Heatmap')
            print(mod_key, 'individual weights matrix shape', df_.shape, '(n_features x n_factors)')

            plt.savefig(os.path.join(self.out_path, mod_key + '_heatmap.png'), dpi=self.dpi, bbox_inches='tight')
            plt.close()
            i = i+1  # counter update


    # This function returns the variance explained by joint, individual and residual factors for each modality
    def explained_variance_ratio(self):
        res = {}
        i = 0  # counter initialization
        for mod_key in self.mod_dict_df.keys():  # iterate over modalities
            df_var = np.var(self.df[i].values)  # variance of original current modality
            res[mod_key] = {"Joint": np.var(self.joint_mats[i]) / df_var,
                            "Individual": np.var(self.individual_mats[i]) / df_var,
                            "Residual": np.var(self.residual_mats[i].values) / df_var}
            i = i+1  # counter update
        return res
    

    # This function plots the variance explained by joint, individual and residual factors for each modality
    def plot_explained_variance(self, var_explained):
        mod_names = []  # names of modalities (to be populated)
        for mod_name, cat in var_explained.items():
            mod_names.append(mod_name)
            categories = cat.keys()  # categories will be ["Joint", "Individual", "Residual"]
        x = range(len(var_explained))  # bar positions
        colors = ["blue", "orange", "green"]

        fig, ax = plt.subplots(figsize=(5,5))
        prev_var_plot = [0.0 for i in x]  # previous height for stacking
        for cat, color in zip(categories, colors):
            var_plot = [var[cat] for var in var_explained.values()]
            ax.bar(x, var_plot, label=cat, bottom=prev_var_plot, color=color)
            prev_var_plot = np.add(prev_var_plot, var_plot)  # update current height for stacking the next bars

        ax.set_xticks(x)
        ax.set_xticklabels(mod_names)
        ax.set_ylabel("Explained variance (fraction)")
        ax.set_title("AJIVE explained variance")
        ax.legend()
        plt.savefig(os.path.join(self.out_path, 'mod_contrib.png'), dpi=self.dpi, bbox_inches='tight')
        plt.close()


    # This function plots the detailed variability captured by AJIVE across the modalities
    def plot_blocks(self):
        n_views = len(self.df)
        blocks = [self.df, self.joint_mats, self.individual_mats, self.residual_mats]  # raw data, joint, individual, residual matrices
        names = ["Raw Data", "Joint", "Individual", "Residual"]
        n_blocks = len(blocks)
        plt.figure(figsize=[20, 10])
        i = 0  # counter initialization
        for mod_key in self.mod_dict_df.keys():
            for j in range(n_blocks):
                plt.subplot(n_blocks, n_views, j*n_views+i+1)
                sns.heatmap(blocks[j][i], xticklabels=False, yticklabels=False, cmap="RdBu", center=0.0)
                plt.title(f"{mod_key}: {names[j]}")
            i = i+1  # counter update
        plt.savefig(os.path.join(self.out_path, 'mod_contrib_details.png'), dpi=self.dpi, bbox_inches='tight')
        plt.close()




# Concatenation
class Concatenator(Integrator):
    def __init__(self, mod_dict, seed, out_path, dpi, pca):
        super().__init__(mod_dict, seed, out_path, dpi)

        # Apply PCA to the modalities if requested
        if pca:
            for mod_key, mod_df in self.mod_dict_df.items():  # iterate over the data to integrate, modality by modality
                n_factors = self.mod_dict_n_factors[mod_key]  # number of components for the current modality
                if self.mod_dict_type[mod_key] != "continuous":
                    warnings.warn("Applying PCA to non-continuous dataset!")
                    print("Applying PCA to non-continuous dataset!")
                self.mod_dict_df[mod_key] = principal_components(df=mod_df.copy(), n_comp=n_factors, name=mod_key, seed=self.seed, 
                                                                 out_path=self.out_path, dpi=self.dpi)

    
    # This function returns the result of the concatenation of input datasets
    def fit_transform(self):
        if self.n_modalities == 0:  # no modalities to integrate: return None
            return None
        first_done = False  # iteration marker
        integrated_df = None
        for df in self.mod_dict_df.values():
            if first_done:
                integrated_df = integrated_df.join(df, how="outer")  # join subsequent datasets
            else:
                integrated_df = df.copy()  # first dataset
                first_done = True  # update iteration marker
        return integrated_df
