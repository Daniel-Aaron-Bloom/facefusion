//! Which source face goes on which target face.
//!
//! Target faces are *numbered*. When the user painted target faces, the numbers are their places in that list, and a
//! face of a frame has the number of the painted face it is most like (so it keeps its source face as it moves
//! around, or the video's faces come and go). Otherwise the numbers are those of the faces the selector considers in
//! the reference picture (the target image itself, or a video's reference frame), in the selector's order.
//!
//! A face takes the source face it was assigned. Without an assignment it takes the source face meant for "the
//! rest", if there is one. Failing that it takes source face *n* for its number *n*, starting over when there are
//! fewer source faces than faces; a face with no number (one the selector processes that nobody painted) is left
//! alone.

use crate::{
    faces::{Face, face_distance},
    settings::SourceSettings,
};

/// How alike a face is to a picked target face: to the nearest of the places it was found.
fn distance(face: &Face, target: &[Face]) -> f32 {
    target
        .iter()
        .map(|sample| face_distance(face, sample))
        .fold(f32::INFINITY, f32::min)
}

/// For each of `faces`, the number of the face in `numbered` it is most like, if it is like any (a distance of at most
/// `within`). A number goes to the faces that are nearest to it, as many as `capacity` says (one, where it says nothing:
/// a person is in a frame once, and a lookalike must not take the number away). A numbered face is made of the places
/// it was found (several, when it was picked in several frames); two of them in one frame make it two faces of that
/// frame, a person and their reflection.
pub fn numbers_of(
    faces: &[Face],
    numbered: &[Vec<Face>],
    capacity: &[usize],
    within: f32,
) -> Vec<Option<usize>> {
    let mut pairs: Vec<(f32, usize, usize)> = faces
        .iter()
        .enumerate()
        .flat_map(|(i, face)| {
            numbered
                .iter()
                .enumerate()
                .map(move |(n, target)| (distance(face, target), i, n))
        })
        .filter(|(d, ..)| *d <= within)
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut numbers = vec![None; faces.len()];
    let mut taken = vec![0; numbered.len()];
    for (_, i, n) in pairs {
        if numbers[i].is_none() && taken[n] < capacity.get(n).copied().unwrap_or(1) {
            numbers[i] = Some(n);
            taken[n] += 1;
        }
    }
    numbers
}

/// The source face (an index among `identities`) each face takes; `None` leaves the face alone. `numbers` are the
/// faces' numbers, `None` for a face that is not among the numbered ones.
pub fn cast(
    numbers: &[Option<usize>],
    s: &SourceSettings,
    identities: usize,
) -> Vec<Option<usize>> {
    if identities == 0 {
        return vec![None; numbers.len()];
    }
    if !s.casts(identities) {
        // one source face and nothing said about it: every face takes it
        return vec![Some(0); numbers.len()];
    }
    // faces nobody assigned: the source face for the rest, if there is one
    let rest = s.rest.filter(|r| *r < identities);
    numbers
        .iter()
        .map(|number| {
            // the last word wins; an assignment to a source face that is not there any more is ignored
            let assigned = number.and_then(|number| {
                s.assignments
                    .iter()
                    .rfind(|a| a.face == number && a.source.is_none_or(|i| i < identities))
            });
            match assigned {
                Some(assignment) => assignment.source,
                // taking turns, unless one source face takes them all
                None => rest.or(number.map(|number| number % identities)),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        faces::BBox,
        settings::{FaceAssignment, TargetPick, TargetSample},
    };
    use std::sync::Arc;

    /// A face whose identity is `direction` in the embedding space.
    fn person(direction: [f32; 2]) -> Face {
        let length = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
        let unit = direction.map(|v| v / length);
        let at = [[0.0, 0.0]; 5];
        Face {
            bbox: BBox::new(0.0, 0.0, 10.0, 10.0),
            detector_score: 0.9,
            lm5: at,
            lm5_68: at,
            lm68: [[0.0, 0.0]; 68],
            embedding: Arc::from(direction),
            embedding_norm: Arc::from(unit),
            gender: None,
            age: None,
            race: None,
        }
    }

    /// Each face on its own: faces that were found once.
    fn singly(faces: &[Face]) -> Vec<Vec<Face>> {
        faces.iter().map(|f| vec![f.clone()]).collect()
    }

    #[test]
    fn faces_get_the_number_of_the_reference_face_they_are_like() {
        let reference = singly(&[person([1.0, 0.0]), person([0.0, 1.0])]);
        // the same two people, met in the other order, a little off
        let frame = [person([0.05, 1.0]), person([1.0, 0.05])];
        assert_eq!(
            numbers_of(&frame, &reference, &[], 0.3),
            [Some(1), Some(0)],
            "the face that looks like the second reference face is face 1, wherever it stands"
        );
        // a stranger has no number, and one reference face is never given to two faces
        let strangers = [person([-1.0, 0.0]), person([1.0, 0.0]), person([1.0, 0.02])];
        assert_eq!(
            numbers_of(&strangers, &reference, &[], 0.3),
            [None, Some(0), None]
        );
    }

    #[test]
    fn a_face_picked_in_several_frames_is_known_by_any_of_them() {
        // the second person was picked twice: facing front, and turned away
        let picked = vec![
            vec![person([1.0, 0.0])],
            vec![person([0.0, 1.0]), person([-1.0, 0.2])],
        ];
        let turned = [person([-1.0, 0.1])];
        assert_eq!(numbers_of(&turned, &picked, &[], 0.3), [Some(1)]);
        let singly = singly(&[person([1.0, 0.0]), person([0.0, 1.0])]);
        assert_eq!(
            numbers_of(&turned, &singly, &[], 0.3),
            [None],
            "which the front view alone would not give"
        );
    }

    #[test]
    fn a_face_group_takes_as_many_faces_of_a_frame_as_it_has_places_there() {
        // a person and their reflection, clicked as one face group; a lookalike stands beside them
        let both = vec![vec![person([1.0, 0.0]), person([1.0, 0.01])]];
        let frame = [
            person([1.0, 0.02]),
            person([1.0, 0.0]),
            person([1.0, 0.04]),
            person([0.0, 1.0]),
        ];
        assert_eq!(
            numbers_of(&frame, &both, &[2], 0.3),
            [Some(0), Some(0), None, None],
            "the two nearest, and not the third that looks like them too"
        );
        assert_eq!(
            numbers_of(&frame, &both, &[], 0.3).iter().flatten().count(),
            1,
            "where nothing is said a number is one face"
        );
    }

    #[test]
    fn a_face_is_always_like_itself() {
        let reference = [person([1.0, 0.0])];
        assert_eq!(
            numbers_of(&reference.clone(), &singly(&reference), &[], 0.0),
            [Some(0)],
            "even when no distance is allowed"
        );
    }

    #[test]
    fn faces_take_the_source_faces_in_turn_unless_told_otherwise() {
        let numbers = [Some(0), Some(1), Some(2), None];
        let mut s = SourceSettings::default();
        assert_eq!(
            cast(&numbers, &s, 1),
            [Some(0); 4],
            "one source face goes on every face, numbered or not"
        );
        assert_eq!(
            cast(&numbers, &s, 2),
            [Some(0), Some(1), Some(0), None],
            "with several, an unnumbered face is left alone and the numbers wrap around"
        );
        s.assignments = vec![
            FaceAssignment {
                face: 0,
                source: Some(1),
            },
            FaceAssignment {
                face: 1,
                source: None,
            },
            FaceAssignment {
                face: 2,
                source: Some(7),
            }, // there is no source face 7
            FaceAssignment {
                face: 0,
                source: Some(0),
            }, // the last word on face 0
        ];
        assert_eq!(
            cast(&numbers, &s, 2),
            [Some(0), None, Some(0), None],
            "an assignment can skip a face, and one that names a missing source face is ignored"
        );
        assert_eq!(cast(&numbers, &s, 0), [None; 4], "nothing to swap in");
    }

    fn pick() -> TargetPick {
        TargetPick::new(vec![TargetSample {
            frame: 0,
            bbox: [0.0, 0.0, 1.0, 1.0],
        }])
    }

    #[test]
    fn painted_faces_take_what_they_were_given_or_take_turns() {
        let numbers = [Some(0), Some(1), Some(2), None];
        let mut s = SourceSettings {
            targets: vec![pick(), pick(), pick()],
            assignments: vec![
                FaceAssignment {
                    face: 2,
                    source: Some(1),
                },
                FaceAssignment {
                    face: 0,
                    source: Some(0),
                },
            ],
            ..SourceSettings::default()
        };
        assert_eq!(
            cast(&numbers, &s, 2),
            [Some(0), Some(1), Some(1), None],
            "a painted face nobody assigned takes its turn (face 1: source face 1), and a face that is none of them nothing"
        );
        s.rest = Some(1);
        assert_eq!(
            cast(&numbers, &s, 2),
            [Some(0), Some(1), Some(1), Some(1)],
            "a source face can take all the others, strangers too"
        );
        s.assignments.push(FaceAssignment {
            face: 1,
            source: None,
        });
        assert_eq!(
            cast(&numbers, &s, 2)[1],
            None,
            "unless a face is told to be left alone"
        );
        s.rest = Some(5);
        assert_eq!(
            cast(&[None], &s, 2),
            [None],
            "a source face that is not there takes nothing"
        );
    }

    #[test]
    fn assignments_alone_make_one_source_face_choosy() {
        let s = SourceSettings {
            assignments: vec![FaceAssignment {
                face: 1,
                source: None,
            }],
            ..SourceSettings::default()
        };
        assert_eq!(
            cast(&[Some(0), Some(1), None], &s, 1),
            [Some(0), None, None]
        );
    }
}
