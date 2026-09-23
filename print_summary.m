function print_summary(results, sessions)
    
    for s = 1:length(sessions)
        fprintf('\n\n')
        drug = sessions{s};

        % AWAKE RESULTS
        aw_ising_fc     = results.(drug).ising.awake.fc;
        aw_ising_fc_m   = results.(drug).validation.awake.R_ee_mm;
        aw_l            = results.(drug).ising.awake.params.lambda;
        aw_b            = results.(drug).ising.awake.params.beta;
        aw_rbm_fc       = results.(drug).rbm.awake.fc;
        aw_rbm_J_er     = results.(drug).rbm.awake.mae_J;
        aw_rbm_rate_er  = results.(drug).rbm.awake.mae_rate;
        aw_C            = results.(drug).thermo.awake.C;
        aw_ddc_R2       = results.(drug).ddc.awake.R2;

        % DEEP SLEEP RESULTS
        an_ising_fc     = results.(drug).ising.anesth.fc;
        an_ising_fc_m   = results.(drug).validation.anesth.R_ee_mm;
        an_l            = results.(drug).ising.anesth.params.lambda;
        an_b            = results.(drug).ising.anesth.params.beta;
        an_rbm_fc       = results.(drug).rbm.anesth.fc;
        an_rbm_J_er     = results.(drug).rbm.anesth.mae_J;
        an_rbm_rate_er  = results.(drug).rbm.anesth.mae_rate;
        an_C            = results.(drug).thermo.anesth.C;
        an_ddc_R2       = results.(drug).ddc.anesth.R2;

        % RECOVERY RESULTS
        rec_ising_fc    = results.(drug).ising.recovery.fc;
        rec_ising_fc_m   = results.(drug).validation.recovery.R_ee_mm;
        rec_l           = results.(drug).ising.recovery.params.lambda;
        rec_b           = results.(drug).ising.recovery.params.beta;
        rec_rbm_fc      = results.(drug).rbm.recovery.fc;
        rec_rbm_J_er    = results.(drug).rbm.recovery.mae_J;
        rec_rbm_rate_er = results.(drug).rbm.recovery.mae_rate;
        rec_C           = results.(drug).thermo.recovery.C;
        rec_ddc_R2       = results.(drug).ddc.recovery.R2;

        fprintf('DRUG: %s\n', drug)
        fprintf('   ISING MODEL (%s)...\n', drug)
        fprintf('       --> AWAKE...\n')
        fprintf('               --> F_c     = %.4f\n', aw_ising_fc)
        fprintf('               --> F_c*    = %.4f\n', aw_ising_fc_m)
        fprintf('               --> LAMBDA  = %.2f\n', aw_l)
        fprintf('               --> BETA    = %.2f\n', aw_b)
        fprintf('       --> DEEP ANESTHESIA...\n')
        fprintf('               --> F_c     = %.4f\n', an_ising_fc)
        fprintf('               --> F_c*    = %.4f\n', an_ising_fc_m)
        fprintf('               --> LAMBDA  = %.2f\n', an_l)
        fprintf('               --> BETA    = %.2f\n', an_b)
        fprintf('       --> RECOVERY...\n')
        fprintf('               --> F_c     = %.4f\n', rec_ising_fc)
        fprintf('               --> F_c*    = %.4f\n', rec_ising_fc_m)
        fprintf('               --> LAMBDA  = %.2f\n', rec_l)
        fprintf('               --> BETA    = %.2f\n', rec_b)
        fprintf('\n\n')
        fprintf('   RBM MODEL (%s)...\n', drug)
        fprintf('       --> AWAKE...\n')
        fprintf('               --> F_c     (R)     = %.4f\n', aw_rbm_fc)
        fprintf('               --> 2nd ER  (MoM)   = %.5f\n', aw_rbm_J_er)
        fprintf('               --> 1st ER  (MoM)   = %.5f\n', aw_rbm_rate_er)
        fprintf('       --> DEEP ANESTHESIA...\n')
        fprintf('               --> F_c     (R)     = %.4f\n', an_rbm_fc)
        fprintf('               --> 2nd ER  (MoM)   = %.5f\n', an_rbm_J_er)
        fprintf('               --> 1st ER  (MoM)   = %.5f\n', an_rbm_rate_er)
        fprintf('       --> RECOVERY...\n')
        fprintf('               --> F_c     (R)     = %.4f\n', rec_rbm_fc)
        fprintf('               --> 2nd ER  (MoM)   = %.5f\n', rec_rbm_J_er)
        fprintf('               --> 1st ER  (MoM)   = %.5f\n', rec_rbm_rate_er)
        fprintf('\n\n')
        fprintf('   THERMODYNAMIC STATISTICS (%s)...\n', drug)
        fprintf('       --> AWAKE...\n')
        fprintf('               --> SPECIFIC HEAT   = %.4f\n', aw_C)
        fprintf('       --> DEEP ANESTHESIA...\n')
        fprintf('               --> SPECIFIC HEAT   = %.4f\n', an_C)
        fprintf('       --> RECOVERY...\n')
        fprintf('               --> SPECIFIC HEAT   = %.4f\n', rec_C)
        fprintf('\n\n')
        fprintf('   DYNAMICAL DIFFERENTIAL COVARIANCE STATISTICS (%s)...\n', drug)
        fprintf('       --> AWAKE...\n')
        fprintf('               --> R^2   = %.4f\n', aw_ddc_R2)
        fprintf('       --> DEEP ANESTHESIA...\n')
        fprintf('               --> R^2   = %.4f\n', an_ddc_R2)
        fprintf('       --> RECOVERY...\n')
        fprintf('               --> R^2   = %.4f\n', rec_ddc_R2)
        
    end

end