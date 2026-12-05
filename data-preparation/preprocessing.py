"""Shared leakage-aware preprocessing for collision classification."""
import pandas as pd
import numpy as np

def regenerate_light_features(df):
    df = df.copy()

    df['light_condition'] = df['light'].str.replace(
        ' with Artificial Lighting',
        '',
        regex=False
    )

    df['artificial_lighting'] = np.where(
        df['light'].eq('Other'),
        'Unknown',
        np.where(
            df['light'].str.contains(
                'Artificial Lighting',
                case=False,
                na=False
            ),
            'Yes',
            'No'
        )
    )

    return df


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def preprocess_data(train, validation, age_df):

    assert train.index.is_unique and validation.index.is_unique
    assert train.index.intersection(validation.index).empty
    train = train.copy()
    validation = validation.copy()

    # 1. Separate person-level age records
    age_train = age_df[
        age_df['collision_id'].isin(train.index)
    ].copy()

    age_val = age_df[
        age_df['collision_id'].isin(validation.index)
    ].copy()

    # 2. Calculate age medians using training data only
    age_medians = age_train.groupby('road_user')['invage'].median()
    global_median = age_train['invage'].median()

    # 3. Impute and aggregate ages
    def process_age(df):
        df = df.copy()

        df['invage'] = (
            df['invage']
            .astype(float)
            .fillna(df['road_user'].map(age_medians))
            .fillna(global_median)
            .round()
            .astype('Int64')
        )

        return df.groupby('collision_id')['invage'].agg(
            mean_age='mean',
            min_age='min',
            max_age='max'
        )

    train = train.join(process_age(age_train))
    validation = validation.join(process_age(age_val))

    # 4. Handle collisions without applicable age records
    age_columns = ['mean_age', 'min_age', 'max_age']
    integer_age_columns = ['min_age', 'max_age']

    age_feature_medians = train[age_columns].median()

    age_feature_medians[integer_age_columns] = (
        age_feature_medians[integer_age_columns].round()
    )

    train[age_columns] = train[age_columns].fillna(
        age_feature_medians
    )

    validation[age_columns] = validation[age_columns].fillna(
        age_feature_medians
    )

    train[integer_age_columns] = train[integer_age_columns].astype('Int64')
    validation[integer_age_columns] = validation[integer_age_columns].astype('Int64')

    # 5. Mode imputation
    mode_columns = [
        'road_category',
        'road_surface',
        'weather_condition',
        'light',
        'impactype'
    ]

    mode_imputer = SimpleImputer(strategy='most_frequent')

    train[mode_columns] = mode_imputer.fit_transform(
        train[mode_columns]
    )

    validation[mode_columns] = mode_imputer.transform(
        validation[mode_columns]
    )

    # 6. Unknown category imputation
    unknown_columns = ['wardname', 'location_type']

    train[unknown_columns] = train[unknown_columns].fillna('Unknown')
    validation[unknown_columns] = validation[unknown_columns].fillna('Unknown')

    # 7. Coordinate imputation
    coordinate_columns = ['longitude', 'latitude']

    median_imputer = SimpleImputer(strategy='median')

    train[coordinate_columns] = median_imputer.fit_transform(
        train[coordinate_columns]
    )

    validation[coordinate_columns] = median_imputer.transform(
        validation[coordinate_columns]
    )

    # 8. Regenerate lighting features
    train = regenerate_light_features(train).drop(columns=['light'])

    validation = regenerate_light_features(validation).drop(
        columns=['light']
    )

    # 9. Identify feature types
    categorical_columns = train.select_dtypes(
        include=['object', 'category', 'string']
    ).columns.tolist()

    for col in ['month', 'day_of_week']:
        if col not in categorical_columns:
            categorical_columns.append(col)

    binary_columns = [
        col for col in train.columns
        if col not in categorical_columns
        and train[col].isin([0, 1]).all()
    ]

    numerical_columns = [
        col for col in train.columns
        if col not in categorical_columns
        and col not in binary_columns
    ]

    # 10. One-hot encoding
    train = pd.get_dummies(
        train,
        columns=categorical_columns,
        dtype=int
    )

    validation = pd.get_dummies(
        validation,
        columns=categorical_columns,
        dtype=int
    )

    # Align validation columns with training columns
    validation = validation.reindex(
        columns=train.columns,
        fill_value=0
    )

    # 11. Standardization
    train[numerical_columns] = train[numerical_columns].astype(float)
    validation[numerical_columns] = validation[numerical_columns].astype(float)
    scaler = StandardScaler()

    train[numerical_columns] = scaler.fit_transform(
        train[numerical_columns]
    )

    validation[numerical_columns] = scaler.transform(
        validation[numerical_columns]
    )

    assert train.columns.equals(validation.columns)
    assert not train.isna().any().any() and not validation.isna().any().any()
    return train, validation
